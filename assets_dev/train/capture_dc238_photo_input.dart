// Standalone CPU companion to test/ocr/input_parity_audit_test.dart.
// It injects the same fake detector into the production BandNetCrnnEngine.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:sugarscan/features/scan/photo_preprocessor.dart';
import 'package:sugarscan/ocr/src/engine/ocr_engine.dart';
import 'package:sugarscan/ocr/src/engine/ocr_frame.dart';
import 'package:sugarscan/ocr/src/engines/bandnet_crnn/bandnet_crnn_engine.dart';
import 'package:sugarscan/ocr/src/engines/bandnet_crnn/deploy_model.dart';
import 'package:sugarscan/ocr/src/engines/bandnet_crnn/deploy_preprocess.dart';

class _CaptureModel implements DeployOnnxModel {
  Float32List? input;

  @override
  Future<Map<String, Float32List>> run(Float32List input) async {
    this.input = Float32List.fromList(input);
    return {
      'obj': Float32List(1600)..fillRange(0, 1600, -10),
      'reg': Float32List(6400),
    };
  }

  @override
  Future<void> dispose() async {}
}

void _save(String path, Uint8List bytes) {
  final file = File(path);
  file.createSync(exclusive: true);
  file.writeAsBytesSync(bytes);
}

Future<Map<String, Object>> _capture(String path, String prefix) async {
  final bytes = File(path).readAsBytesSync();
  final decoded = img.decodeImage(bytes);
  if (decoded == null) throw StateError('encoded JPEG decode failed: $path');
  final gray = Uint8List(decoded.width * decoded.height);
  var i = 0;
  for (final pixel in decoded) {
    gray[i++] = (.299 * pixel.r + .587 * pixel.g + .114 * pixel.b)
        .round()
        .clamp(0, 255);
  }
  final model = _CaptureModel();
  final engine = BandNetCrnnEngine(
    detectorLoader: () async => model,
    readerLoader: () async => _CaptureModel(),
  );
  try {
    await engine.initialize(const OcrEngineConfig());
    await engine.recognize(
      OcrFrame(
        bytes: bytes,
        format: OcrImageFormat.png,
        width: decoded.width,
        height: decoded.height,
      ),
    );
    final captured = model.input!;
    final reference = DeployPreprocess.letterbox(
      gray,
      decoded.width,
      decoded.height,
      640,
    ).pixels;
    for (var i = 0; i < captured.length; i++) {
      if (captured[i] != reference[i]) {
        throw StateError('private decode path differs: $path tensor index $i');
      }
    }
    _save('${prefix}_gray.bin', gray);
    _save('${prefix}_detector.f32', captured.buffer.asUint8List());
    final aligned = preprocessPhotoForEngine(bytes);
    final record = <String, Object>{
      'width': decoded.width,
      'height': decoded.height,
      'slot_alignment': aligned == null
          ? 'fallback_original'
          : '${aligned.width}x${aligned.height}',
    };
    if (aligned == null) return record;
    model.input = null;
    await engine.recognize(aligned);
    final after = model.input!;
    _save('${prefix}_aligned_gray.bin', aligned.bytes);
    _save('${prefix}_aligned_detector.f32', after.buffer.asUint8List());
    var sum = 0.0, maximum = 0.0;
    for (var j = 0; j < after.length; j++) {
      final diff = (after[j] - captured[j]).abs();
      sum += diff;
      if (diff > maximum) maximum = diff;
    }
    record['aligned_width'] = aligned.width;
    record['aligned_height'] = aligned.height;
    record['raw_vs_aligned_detector_tensor'] = {
      'mean_abs': sum / after.length,
      'max_abs': maximum,
    };
    return record;
  } finally {
    await engine.dispose();
  }
}

Future<void> main(List<String> args) async {
  final spec =
      jsonDecode(File(args.single).readAsStringSync()) as Map<String, dynamic>;
  final output = spec['out'] as String;
  final records = <String, Object>{};
  for (final row in (spec['cases'] as List).cast<Map<String, dynamic>>()) {
    final id = row['id'] as String;
    records[id] = await _capture(row['path'] as String, '$output/$id');
    stdout.writeln(id);
  }
  _save(
    '$output/dart_capture.json',
    Uint8List.fromList(utf8.encode(jsonEncode(records))),
  );
}

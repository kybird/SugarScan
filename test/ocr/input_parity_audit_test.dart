import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:sugarscan/features/scan/photo_preprocessor.dart';
import 'package:sugarscan/ocr/testing.dart';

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

void main() {
  final specPath = Platform.environment['SUGARSCAN_PARITY_SPEC'];
  test(
    'capture actual encoded-photo detector input and optional slot route',
    () async {
      final spec =
          jsonDecode(File(specPath!).readAsStringSync())
              as Map<String, dynamic>;
      final output = spec['out'] as String;
      final records = <String, Object>{};
      for (final row in (spec['cases'] as List).cast<Map<String, dynamic>>()) {
        final bytes = File(row['path'] as String).readAsBytesSync();
        final decoded = img.decodeImage(bytes)!;
        final gray = Uint8List(decoded.width * decoded.height);
        var i = 0;
        for (final p in decoded) {
          gray[i++] = (.299 * p.r + .587 * p.g + .114 * p.b).round().clamp(
            0,
            255,
          );
        }
        final model = _CaptureModel();
        final engine = BandNetCrnnEngine(
          detectorLoader: () async => model,
          readerLoader: () async => _CaptureModel(),
        );
        await engine.initialize(const OcrEngineConfig());
        await engine.recognize(
          OcrFrame(
            bytes: bytes,
            format: OcrImageFormat.jpeg,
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
        expect(
          captured,
          orderedEquals(reference),
          reason: 'actual private decode path differs',
        );
        final id = row['id'] as String;
        File('$output/${id}_gray.bin').writeAsBytesSync(gray);
        File(
          '$output/${id}_detector.f32',
        ).writeAsBytesSync(captured.buffer.asUint8List());
        final aligned = preprocessPhotoForEngine(bytes);
        final record = <String, Object>{
          'width': decoded.width,
          'height': decoded.height,
          'slot_alignment': aligned == null
              ? 'fallback_original'
              : '${aligned.width}x${aligned.height}',
        };
        if (aligned != null) {
          File(
            '$output/${id}_aligned_gray.bin',
          ).writeAsBytesSync(aligned.bytes);
          record['aligned_width'] = aligned.width;
          record['aligned_height'] = aligned.height;
          await engine.recognize(aligned);
          final after = model.input!;
          var sum = 0.0, maximum = 0.0;
          for (var j = 0; j < after.length; j++) {
            final diff = (after[j] - captured[j]).abs();
            sum += diff;
            if (diff > maximum) maximum = diff;
          }
          record['raw_vs_aligned_detector_tensor'] = {
            'mean_abs': sum / after.length,
            'max_abs': maximum,
          };
          File(
            '$output/${id}_aligned_detector.f32',
          ).writeAsBytesSync(after.buffer.asUint8List());
        }
        records[id] = record;
        await engine.dispose();
      }
      File('$output/dart_capture.json').writeAsStringSync(jsonEncode(records));
    },
    skip: specPath == null ? 'opt-in audit: set SUGARSCAN_PARITY_SPEC' : false,
    timeout: const Timeout(Duration(minutes: 8)),
  );
}

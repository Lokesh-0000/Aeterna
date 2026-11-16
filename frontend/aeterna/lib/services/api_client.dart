import 'dart:io';

import 'package:http_parser/http_parser.dart';
import 'package:http/http.dart' as http;

class ApiClient {
  static const String baseUrl = 'https://chute-tightwad-richly.ngrok-free.dev';

  Future<String> identifyFood(File imageFile) async {
    try {
      var request = http.MultipartRequest('POST', Uri.parse('$baseUrl/meal'));

      request.fields['meal_description'] = 'Meal captured from Aeterna app';

      request.files.add(
        await http.MultipartFile.fromPath(
          'image',
          imageFile.path,
          contentType: MediaType('image', 'jpeg'),
        ),
      );

      var response = await request.send();

      if (response.statusCode == 200) {
        var responseData = await response.stream.bytesToString();
        return responseData;
      } else {
        return 'Server Error: ${response.statusCode}';
      }
    } catch (e) {
      return 'Connection failed. Is the FastAPI backend running?\nError: $e';
    }
  }
}

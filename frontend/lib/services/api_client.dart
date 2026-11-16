import "dart:io";

import "package:dio/dio.dart";
import "package:flutter/foundation.dart";
import "package:pretty_dio_logger/pretty_dio_logger.dart";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// On Android emulators, `10.0.2.2` is the loopback alias that routes traffic
/// to the host machine where the FastAPI server listens on port 8000.
/// On physical devices, replace this with your machine'"'"'s LAN IP (e.g. 192.168.x.x).
const String _kEmulatorBaseUrl = "http://10.0.2.2:8000";
const String _kPhysicalDeviceBaseUrl =
    "http://192.168.29.66:8000"; // <-- update per environment

String get _baseUrl => kIsWeb ? "http://localhost:8000" : _kEmulatorBaseUrl;

// ---------------------------------------------------------------------------
// Response Models
// ---------------------------------------------------------------------------

class MealAnalysisResult {
  final String mealDescription;
  final double lifeMinuteDelta;
  final String explanation;
  final Map<String, dynamic>? nutritionBreakdown;

  const MealAnalysisResult({
    required this.mealDescription,
    required this.lifeMinuteDelta,
    required this.explanation,
    this.nutritionBreakdown,
  });

  factory MealAnalysisResult.fromJson(Map<String, dynamic> json) {
    return MealAnalysisResult(
      // Backend returns meal_description (snake_case) — standard FastAPI convention.
      mealDescription: json["meal_description"] as String? ?? "",
      // Dart deserializes JSON numbers as num. Cast explicitly to avoid type errors
      // when the Python backend serializes numpy.float64 (which becomes a JSON number).
      lifeMinuteDelta: (json["life_minute_delta"] as num).toDouble(),
      explanation: json["explanation"] as String? ?? "",
      nutritionBreakdown: json["nutrition_breakdown"] as Map<String, dynamic>?,
    );
  }
}

// ---------------------------------------------------------------------------
// API Client
// ---------------------------------------------------------------------------

class ApiClient {
  ApiClient._internal();

  static final ApiClient instance = ApiClient._internal();

  late final Dio _dio = _buildDio();

  Dio _buildDio() {
    final dio = Dio(
      BaseOptions(
        baseUrl: _baseUrl,
        connectTimeout: const Duration(seconds: 15),
        receiveTimeout: const Duration(
          seconds: 60,
        ), // Vision inference can be slow
        headers: {HttpHeaders.acceptHeader: "application/json"},
      ),
    );

    // Log requests/responses in debug mode only — never in release builds.
    if (kDebugMode) {
      dio.interceptors.add(
        PrettyDioLogger(
          requestHeader: true,
          requestBody: true,
          responseBody: true,
          responseHeader: false,
          error: true,
          compact: true,
        ),
      );
    }

    // Global error interceptor — maps HTTP status codes to domain exceptions.
    dio.interceptors.add(
      InterceptorsWrapper(
        onError: (DioException e, ErrorInterceptorHandler handler) {
          if (e.response != null) {
            debugPrint(
              "[AeternaAPI] Error ${e.response!.statusCode}: ${e.response!.data}",
            );
          } else {
            debugPrint("[AeternaAPI] Network error: ${e.message}");
          }
          handler.next(e);
        },
      ),
    );

    return dio;
  }

  // -------------------------------------------------------------------------
  // POST /meal
  // -------------------------------------------------------------------------
  /// Submits a meal image + text description to the FastAPI backend.
  ///
  /// The request is sent as `multipart/form-data` matching the endpoint signature:
  ///   meal_description: str = Form(...)
  ///   image:            UploadFile = File(...)
  ///
  /// [imageFile]        — The [File] selected via image_picker.
  /// [mealDescription]  — Free-text description from the user (e.g. "grilled salmon").
  Future<MealAnalysisResult> analyzeMeal({
    required File imageFile,
    required String mealDescription,
  }) async {
    final fileName = imageFile.path.split(Platform.pathSeparator).last;

    final formData = FormData.fromMap({
      "meal_description": mealDescription,
      "image": await MultipartFile.fromFile(
        imageFile.path,
        filename: fileName,
        // Explicitly declare MIME type so FastAPI'"'"'s UploadFile.content_type is populated.
        contentType: DioMediaType("image", _inferImageSubtype(fileName)),
      ),
    });

    final response = await _dio.post<Map<String, dynamic>>(
      "/meal",
      data: formData,
    );

    return MealAnalysisResult.fromJson(response.data!);
  }

  // -------------------------------------------------------------------------
  // GET /health  (optional liveness probe)
  // -------------------------------------------------------------------------
  Future<bool> checkHealth() async {
    try {
      final response = await _dio.get<Map<String, dynamic>>("/");
      return response.statusCode == 200;
    } on DioException {
      return false;
    }
  }

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------
  String _inferImageSubtype(String fileName) {
    final ext = fileName.split(".").last.toLowerCase();
    return switch (ext) {
      "jpg" || "jpeg" => "jpeg",
      "png" => "png",
      "webp" => "webp",
      "heic" => "heic",
      _ => "jpeg",
    };
  }
}

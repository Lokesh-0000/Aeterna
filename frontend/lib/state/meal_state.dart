import "dart:io";
import "package:flutter_riverpod/flutter_riverpod.dart";
import "../services/api_client.dart";

// ---------------------------------------------------------------------------
// State definition
// ---------------------------------------------------------------------------

enum MealAnalysisStatus { idle, loading, success, error }

class MealAnalysisState {
  final MealAnalysisStatus status;
  final MealAnalysisResult? result;
  final String? errorMessage;
  final File? selectedImage;

  const MealAnalysisState({
    this.status = MealAnalysisStatus.idle,
    this.result,
    this.errorMessage,
    this.selectedImage,
  });

  MealAnalysisState copyWith({
    MealAnalysisStatus? status,
    MealAnalysisResult? result,
    String? errorMessage,
    File? selectedImage,
  }) {
    return MealAnalysisState(
      status: status ?? this.status,
      result: result ?? this.result,
      errorMessage: errorMessage ?? this.errorMessage,
      selectedImage: selectedImage ?? this.selectedImage,
    );
  }
}

// ---------------------------------------------------------------------------
// Notifier
// ---------------------------------------------------------------------------

class MealAnalysisNotifier extends StateNotifier<MealAnalysisState> {
  MealAnalysisNotifier() : super(const MealAnalysisState());

  final _api = ApiClient.instance;

  void setSelectedImage(File image) {
    state = state.copyWith(
      selectedImage: image,
      status: MealAnalysisStatus.idle,
    );
  }

  Future<void> submitMeal(String description) async {
    if (state.selectedImage == null) return;

    state = state.copyWith(status: MealAnalysisStatus.loading);

    try {
      final result = await _api.analyzeMeal(
        imageFile: state.selectedImage!,
        mealDescription: description,
      );
      state = state.copyWith(
        status: MealAnalysisStatus.success,
        result: result,
      );
    } catch (e) {
      state = state.copyWith(
        status: MealAnalysisStatus.error,
        errorMessage: e.toString(),
      );
    }
  }

  void reset() => state = const MealAnalysisState();
}

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

final mealAnalysisProvider =
    StateNotifierProvider<MealAnalysisNotifier, MealAnalysisState>(
  (ref) => MealAnalysisNotifier(),
);

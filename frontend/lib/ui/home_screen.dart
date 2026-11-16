import "dart:io";
import "package:flutter/material.dart";
import "package:flutter_riverpod/flutter_riverpod.dart";
import "package:image_picker/image_picker.dart";
import "package:fl_chart/fl_chart.dart";
import "../state/meal_state.dart";
import "../services/api_client.dart";

// ---------------------------------------------------------------------------
// Home Screen — entry-point widget
// ---------------------------------------------------------------------------

class HomeScreen extends ConsumerStatefulWidget {
  const HomeScreen({super.key});

  @override
  ConsumerState<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends ConsumerState<HomeScreen> {
  final _descriptionController = TextEditingController();
  final _picker = ImagePicker();

  @override
  void dispose() {
    _descriptionController.dispose();
    super.dispose();
  }

  // ── Image picking ─────────────────────────────────────────────────────────

  Future<void> _pickImage(ImageSource source) async {
    final XFile? picked = await _picker.pickImage(
      source: source,
      imageQuality: 85,   // Reduce payload size without destroying model accuracy
      maxWidth: 1024,
      maxHeight: 1024,
    );
    if (picked == null) return;

    ref
        .read(mealAnalysisProvider.notifier)
        .setSelectedImage(File(picked.path));
  }

  void _showImageSourceSheet() {
    showModalBottomSheet(
      context: context,
      builder: (_) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            ListTile(
              leading: const Icon(Icons.camera_alt_outlined),
              title: const Text("Take a photo"),
              onTap: () {
                Navigator.pop(context);
                _pickImage(ImageSource.camera);
              },
            ),
            ListTile(
              leading: const Icon(Icons.photo_library_outlined),
              title: const Text("Choose from gallery"),
              onTap: () {
                Navigator.pop(context);
                _pickImage(ImageSource.gallery);
              },
            ),
          ],
        ),
      ),
    );
  }

  // ── Submission ────────────────────────────────────────────────────────────

  void _submit() {
    final description = _descriptionController.text.trim();
    if (description.isEmpty) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text("Please describe your meal first.")),
      );
      return;
    }
    FocusScope.of(context).unfocus();
    ref.read(mealAnalysisProvider.notifier).submitMeal(description);
  }

  // ── Build ─────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    final state = ref.watch(mealAnalysisProvider);
    final theme = Theme.of(context);

    return Scaffold(
      appBar: AppBar(
        title: const Text(
          "Aeterna",
          style: TextStyle(fontWeight: FontWeight.w700, letterSpacing: 1.2),
        ),
        centerTitle: true,
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh_outlined),
            tooltip: "Reset",
            onPressed: () => ref.read(mealAnalysisProvider.notifier).reset(),
          ),
        ],
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // ── Meal Image Card ─────────────────────────────────────────────
            _ImageCaptureTile(
              selectedImage: state.selectedImage,
              onTap: _showImageSourceSheet,
            ),
            const SizedBox(height: 16),

            // ── Description Input ───────────────────────────────────────────
            TextField(
              controller: _descriptionController,
              maxLines: 2,
              decoration: InputDecoration(
                labelText: "Describe your meal",
                hintText: "e.g. grilled salmon with quinoa and broccoli",
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
                prefixIcon: const Icon(Icons.edit_note_outlined),
              ),
              textInputAction: TextInputAction.done,
            ),
            const SizedBox(height: 20),

            // ── Submit Button ───────────────────────────────────────────────
            FilledButton.icon(
              onPressed: state.status == MealAnalysisStatus.loading
                  ? null
                  : _submit,
              icon: state.status == MealAnalysisStatus.loading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: Colors.white,
                      ),
                    )
                  : const Icon(Icons.science_outlined),
              label: Text(
                state.status == MealAnalysisStatus.loading
                    ? "Analysing..."
                    : "Analyse Meal",
                style: const TextStyle(fontSize: 16),
              ),
              style: FilledButton.styleFrom(
                padding: const EdgeInsets.symmetric(vertical: 14),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                ),
              ),
            ),
            const SizedBox(height: 28),

            // ── Results / Dashboard ─────────────────────────────────────────
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 400),
              child: switch (state.status) {
                MealAnalysisStatus.idle => const _EmptyDashboard(),
                MealAnalysisStatus.loading => const _LoadingPlaceholder(),
                MealAnalysisStatus.success =>
                  _ResultsDashboard(result: state.result!),
                MealAnalysisStatus.error =>
                  _ErrorBanner(message: state.errorMessage ?? "Unknown error"),
              },
            ),
          ],
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Image Capture Tile
// ---------------------------------------------------------------------------

class _ImageCaptureTile extends StatelessWidget {
  const _ImageCaptureTile({
    required this.selectedImage,
    required this.onTap,
  });

  final File? selectedImage;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        height: 220,
        decoration: BoxDecoration(
          color: Theme.of(context).colorScheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(
            color: Theme.of(context).colorScheme.outline.withOpacity(0.4),
          ),
        ),
        clipBehavior: Clip.antiAlias,
        child: selectedImage != null
            ? Stack(
                fit: StackFit.expand,
                children: [
                  Image.file(selectedImage!, fit: BoxFit.cover),
                  Positioned(
                    right: 8,
                    bottom: 8,
                    child: FloatingActionButton.small(
                      heroTag: "change_image",
                      onPressed: onTap,
                      child: const Icon(Icons.edit_outlined),
                    ),
                  ),
                ],
              )
            : Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(
                    Icons.add_a_photo_outlined,
                    size: 48,
                    color: Theme.of(context).colorScheme.primary,
                  ),
                  const SizedBox(height: 10),
                  Text(
                    "Tap to capture or select a meal photo",
                    style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                          color: Theme.of(context).colorScheme.onSurfaceVariant,
                        ),
                  ),
                ],
              ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Results Dashboard
// ---------------------------------------------------------------------------

class _ResultsDashboard extends StatelessWidget {
  const _ResultsDashboard({required this.result});

  final MealAnalysisResult result;

  @override
  Widget build(BuildContext context) {
    final delta = result.lifeMinuteDelta;
    final isPositive = delta > 0.5;
    final deltaColor = isPositive ? Colors.tealAccent : Colors.redAccent;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        // ── Life Minute Delta Card ──────────────────────────────────────────
        Card(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: BorderSide(color: deltaColor.withOpacity(0.5)),
          ),
          child: Padding(
            padding: const EdgeInsets.all(20),
            child: Column(
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Icon(
                      isPositive
                          ? Icons.trending_up_rounded
                          : Icons.trending_down_rounded,
                      color: deltaColor,
                      size: 28,
                    ),
                    const SizedBox(width: 8),
                    Text(
                      "Life Minute Delta",
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(
                            fontWeight: FontWeight.w600,
                          ),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                Text(
                  delta.toStringAsFixed(3),
                  style: Theme.of(context).textTheme.displaySmall?.copyWith(
                        color: deltaColor,
                        fontWeight: FontWeight.w700,
                      ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 14),

        // ── Explanation Card ────────────────────────────────────────────────
        Card(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "Explanation",
                  style: Theme.of(context).textTheme.labelLarge?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                ),
                const SizedBox(height: 8),
                Text(
                  result.explanation,
                  style: Theme.of(context).textTheme.bodyMedium,
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 14),

        // ── Trend Chart (placeholder sparkline) ─────────────────────────────
        Card(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
          ),
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  "Metabolic Trend",
                  style: Theme.of(context).textTheme.labelLarge?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  height: 150,
                  child: LineChart(
                    _buildSparkline(delta, deltaColor),
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  LineChartData _buildSparkline(double currentDelta, Color color) {
    // Placeholder data points — replace with real longitudinal history from API.
    final spots = [
      FlSpot(0, 0.42),
      FlSpot(1, 0.55),
      FlSpot(2, 0.48),
      FlSpot(3, 0.60),
      FlSpot(4, 0.51),
      FlSpot(5, currentDelta),
    ];

    return LineChartData(
      gridData: const FlGridData(show: false),
      titlesData: const FlTitlesData(show: false),
      borderData: FlBorderData(show: false),
      lineBarsData: [
        LineChartBarData(
          spots: spots,
          isCurved: true,
          color: color,
          barWidth: 2.5,
          belowBarData: BarAreaData(
            show: true,
            color: color.withOpacity(0.12),
          ),
          dotData: FlDotData(
            show: true,
            getDotPainter: (spot, _, __, index) => FlDotCirclePainter(
              radius: index == spots.length - 1 ? 5 : 2,
              color: color,
            ),
          ),
        ),
      ],
    );
  }
}

// ---------------------------------------------------------------------------
// Placeholder / Error widgets
// ---------------------------------------------------------------------------

class _EmptyDashboard extends StatelessWidget {
  const _EmptyDashboard();

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Column(
        children: [
          const SizedBox(height: 20),
          Icon(
            Icons.monitor_heart_outlined,
            size: 56,
            color: Theme.of(context).colorScheme.onSurfaceVariant,
          ),
          const SizedBox(height: 10),
          Text(
            "Your metabolic dashboard will appear here",
            style: Theme.of(context).textTheme.bodySmall?.copyWith(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
          ),
        ],
      ),
    );
  }
}

class _LoadingPlaceholder extends StatelessWidget {
  const _LoadingPlaceholder();

  @override
  Widget build(BuildContext context) {
    return const Padding(
      padding: EdgeInsets.symmetric(vertical: 40),
      child: Center(
        child: Column(
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 14),
            Text("Running vision pipeline and metabolic model..."),
          ],
        ),
      ),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  const _ErrorBanner({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: Theme.of(context).colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          Icon(
            Icons.error_outline,
            color: Theme.of(context).colorScheme.onErrorContainer,
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              message,
              style: TextStyle(
                color: Theme.of(context).colorScheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

import "package:flutter/material.dart";
import "package:flutter_riverpod/flutter_riverpod.dart";
import "ui/home_screen.dart";

void main() {
  // WidgetsFlutterBinding must be initialized before any plugin is used.
  WidgetsFlutterBinding.ensureInitialized();

  runApp(
    // ProviderScope is the root of the Riverpod dependency graph.
    // All providers declared in the app are scoped here.
    const ProviderScope(
      child: AeternaApp(),
    ),
  );
}

class AeternaApp extends StatelessWidget {
  const AeternaApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: "Aeterna",
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF00897B), // Teal — metabolic / health palette
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
        fontFamily: "Inter",
      ),
      home: const HomeScreen(),
    );
  }
}

#!/usr/bin/env python
"""
Quick experiment runner for Phase 2 skin disease detection pipeline.
Executes all implemented models in quick-run mode and generates comprehensive reports.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from datetime import datetime
import time
import json

def run_command(cmd: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {cmd}")
    print(f"{'='*60}")
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        duration = time.time() - start_time
        print(f"✓ SUCCESS ({duration:.1f}s): {description}")
        if result.stdout:
            print("STDOUT:", result.stdout[-500:])  # Last 500 chars
        return True
    except subprocess.CalledProcessError as e:
        duration = time.time() - start_time
        print(f"✗ FAILED ({duration:.1f}s): {description}")
        print(f"Return code: {e.returncode}")
        if e.stdout:
            print("STDOUT:", e.stdout[-500:])
        if e.stderr:
            print("STDERR:", e.stderr[-500:])
        return False

def main():
    """Run quick experiments for all models."""
    print("🚀 Starting Phase 2 Quick Experiments")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Track experiment results
    results = {
        "start_time": datetime.now().isoformat(),
        "experiments": {},
        "summary": {}
    }
    
    # Ensure we're in the right directory
    project_root = Path.cwd()
    print(f"Project root: {project_root}")
    
    # 1. Classical Models (Quick Run)
    classical_success = run_command(
        "python -m src.models.model_classical --quick-run",
        "Classical Models (RandomForest & SVM) - Quick Run"
    )
    results["experiments"]["classical"] = classical_success
    
    # 2. Deep Learning Baseline (Quick Run)
    deep_success = run_command(
        "python -m src.models.model_deep --quick-run --epochs 3 --batch-size 16",
        "Deep Learning (ResNet50) - Quick Run"
    )
    results["experiments"]["deep_learning"] = deep_success
    
    # 3. Feature Fusion (Quick Run)
    fusion_success = run_command(
        "python -m src.models.train_fusion --quick-run --epochs 3 --max-samples 100",
        "Feature Fusion MLP - Quick Run"
    )
    results["experiments"]["feature_fusion"] = fusion_success
    
    # 4. Domain Adaptation (Quick Run)
    domain_adapt_success = run_command(
        "python -m src.models.domain_adapt --method coral --epochs 2 --max-samples 50 --batch-size 8",
        "Domain Adaptation (CORAL) - Quick Run"
    )
    results["experiments"]["domain_adaptation"] = domain_adapt_success
    
    # 5. Cross-Dataset Evaluation (Quick Run)
    cross_dataset_success = run_command(
        "python -m src.models.evaluate_cross_dataset --max-samples 100 --batch-size 16",
        "Cross-Dataset Evaluation - Quick Run"
    )
    results["experiments"]["cross_dataset"] = cross_dataset_success
    
    # 6. Explainability - Grad-CAM (Quick Run)
    gradcam_success = run_command(
        "python -m src.evaluation.gradcam --mode samples --num-samples 3",
        "Grad-CAM Explainability - Quick Run"
    )
    results["experiments"]["gradcam"] = gradcam_success
    
    # 7. Explainability - Embeddings (Quick Run)
    embeddings_success = run_command(
        "python -m src.evaluation.embeddings_visual --mode deep --max-samples 50",
        "Embeddings Visualization - Quick Run"
    )
    results["experiments"]["embeddings"] = embeddings_success
    
    # 8. Comprehensive Visualization & PDF Report
    viz_success = run_command(
        "python -m src.evaluation.visualize_results --create-pdf",
        "Comprehensive Visualization Suite & PDF Report"
    )
    results["experiments"]["visualization"] = viz_success
    
    # Calculate summary statistics
    total_experiments = len(results["experiments"])
    successful_experiments = sum(results["experiments"].values())
    success_rate = successful_experiments / total_experiments * 100
    
    results["end_time"] = datetime.now().isoformat()
    results["summary"] = {
        "total_experiments": total_experiments,
        "successful_experiments": successful_experiments,
        "failed_experiments": total_experiments - successful_experiments,
        "success_rate": success_rate
    }
    
    # Save results to JSON
    results_file = Path("reports") / "quick_experiments_results.json"
    results_file.parent.mkdir(exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print final summary
    print(f"\n{'='*80}")
    print("🎯 QUICK EXPERIMENTS SUMMARY")
    print(f"{'='*80}")
    print(f"📊 Total Experiments: {total_experiments}")
    print(f"✅ Successful: {successful_experiments}")
    print(f"❌ Failed: {total_experiments - successful_experiments}")
    print(f"📈 Success Rate: {success_rate:.1f}%")
    print(f"⏱️  Duration: {datetime.fromisoformat(results['end_time']) - datetime.fromisoformat(results['start_time'])}")
    print(f"💾 Results saved to: {results_file}")
    
    # List generated artifacts
    reports_dir = Path("reports")
    if reports_dir.exists():
        print(f"\n📁 Generated Artifacts in {reports_dir}:")
        
        # Find key artifacts
        artifacts = [
            "phase2_comprehensive_report.pdf",
            "classical_results.txt", 
            "deep_training_log.txt",
            "fusion_metrics.txt",
            "cross_dataset_results.txt",
            "coral_results.txt",
            "figures/model_performance_comparison.png",
            "figures/embeddings/pca_ham10000.png",
            "figures/gradcam/gradcam_sample_01.png"
        ]
        
        for artifact in artifacts:
            artifact_path = reports_dir / artifact
            if artifact_path.exists():
                print(f"  ✓ {artifact}")
            else:
                print(f"  ✗ {artifact}")
    
    print(f"\n🏆 Phase 2 Quick Experiments Complete!")
    
    if success_rate >= 80:
        print("🌟 Excellent! Most experiments completed successfully.")
        return 0
    elif success_rate >= 60:
        print("⚠️  Good progress, but some experiments failed.")
        return 1
    else:
        print("🚨 Many experiments failed. Please check the logs.")
        return 2

if __name__ == "__main__":
    exit(main())
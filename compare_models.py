"""
Compare all trained models and generate comparison visualizations
"""
import json
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import config
from matplotlib.patches import Patch


class ModelComparison:
    def __init__(self):
        self.results_dir = Path(config.RESULTS_DIR)
        self.metrics_dir = self.results_dir / 'metrics'
        self.plots_dir = self.results_dir / 'plots'
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def load_results(self):
        """Load all model results"""
        all_results = {}

        # Traditional CV results
        trad_files = list(self.metrics_dir.glob('trad_cv_*.json'))
        for file in trad_files:
            with open(file, 'r') as f:
                data = json.load(f)
                model_name = f"Traditional CV ({file.stem.split('_')[-2]})"
                if isinstance(data, dict) and 'accuracy' in data:
                    acc = data['accuracy']
                elif isinstance(data, (float, int)):
                    acc = float(data)
                else:
                    raise ValueError(f"Unexpected format in {file}")
                all_results[model_name] = acc

        # ML results
        ml_file = self.metrics_dir / 'ml_results.json'
        if ml_file.exists():
            with open(ml_file, 'r') as f:
                ml_data = json.load(f)
                for model_name, data in ml_data.items():
                    if isinstance(data, dict) and 'accuracy' in data:
                        all_results[f"ML - {model_name}"] = data['accuracy']
                    elif isinstance(data, (float, int)):
                        all_results[f"ML - {model_name}"] = float(data)
                    else:
                        raise ValueError(f"Unexpected format for ML model {model_name}")

        # DL results
        dl_file = self.metrics_dir / 'dl_results.json'
        if dl_file.exists():
            with open(dl_file, 'r') as f:
                dl_data = json.load(f)
                # Cas où le fichier contient directement "accuracy"
                if isinstance(dl_data, dict) and 'accuracy' in dl_data:
                    all_results['DL'] = dl_data['accuracy']
                # Cas avec plusieurs modèles
                else:
                    for model_name, data in dl_data.items():
                        if isinstance(data, dict) and 'accuracy' in data:
                            all_results[f"DL - {model_name}"] = data['accuracy']
                        elif isinstance(data, (float, int)):
                            all_results[f"DL - {model_name}"] = float(data)
                        else:
                            raise ValueError(f"Unexpected format for DL model {model_name}")

        return all_results

    def create_comparison_plot(self, results):
        """Create bar plot comparing all models"""
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

        plt.figure(figsize=(15, 8))
        models = list(sorted_results.keys())
        accuracies = [v * 100 for v in sorted_results.values()]

        colors = []
        for model in models:
            if 'Traditional' in model:
                colors.append('#FF6B6B')
            elif 'ML' in model:
                colors.append('#4ECDC4')
            else:
                colors.append('#45B7D1')

        bars = plt.barh(models, accuracies, color=colors, alpha=0.8, edgecolor='black')
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            plt.text(acc + 0.5, i, f'{acc:.2f}%', va='center', fontsize=10, fontweight='bold')

        plt.xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
        plt.title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
        plt.xlim(0, 105)
        plt.grid(axis='x', alpha=0.3)

        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Traditional CV'),
            Patch(facecolor='#4ECDC4', label='Machine Learning'),
            Patch(facecolor='#45B7D1', label='Deep Learning')
        ]
        plt.legend(handles=legend_elements, loc='lower right', fontsize=10)

        plot_path = self.plots_dir / 'model_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✅ Comparison plot saved: {plot_path}")
        plt.close()

    def create_approach_comparison(self, results):
        """Compare approaches (Traditional vs ML vs DL)"""
        approach_results = {'Traditional CV': [], 'Machine Learning': [], 'Deep Learning': []}
        for model, acc in results.items():
            if 'Traditional' in model:
                approach_results['Traditional CV'].append(acc * 100)
            elif 'ML' in model:
                approach_results['Machine Learning'].append(acc * 100)
            else:
                approach_results['Deep Learning'].append(acc * 100)

        approach_avg = {k: sum(v) / len(v) if v else 0 for k, v in approach_results.items()}

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Bar plot
        approaches = list(approach_avg.keys())
        avgs = list(approach_avg.values())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

        bars = ax1.bar(approaches, avgs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
        for bar, avg in zip(bars, avgs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 1, f'{avg:.2f}%',
                     ha='center', va='bottom', fontsize=12, fontweight='bold')

        ax1.set_ylabel('Average Accuracy (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Average Accuracy by Approach', fontsize=14, fontweight='bold')
        ax1.set_ylim(0, 105)
        ax1.grid(axis='y', alpha=0.3)

        # Box plot
        data_to_plot = [approach_results[k] for k in approaches]
        bp = ax2.boxplot(data_to_plot, labels=approaches, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        ax2.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
        ax2.set_title('Accuracy Distribution by Approach', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plot_path = self.plots_dir / 'approach_comparison.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"✅ Approach comparison saved: {plot_path}")
        plt.close()

        return approach_avg

    def create_summary_table(self, results, approach_avg):
        """Create and save summary table"""
        summary_data = []
        for model, acc in results.items():
            approach = 'Traditional CV' if 'Traditional' in model else \
                'Machine Learning' if 'ML' in model else 'Deep Learning'
            summary_data.append({'Model': model, 'Approach': approach, 'Accuracy (%)': f"{acc * 100:.2f}"})

        df = pd.DataFrame(summary_data)
        df = df.sort_values('Accuracy (%)', ascending=False)

        csv_path = self.results_dir / 'model_comparison_summary.csv'
        df.to_csv(csv_path, index=False)
        print(f"✅ Summary table saved: {csv_path}")

        print("\n" + "=" * 80)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 80)
        print(df.to_string(index=False))

        print("\n" + "=" * 80)
        print("APPROACH AVERAGES")
        print("=" * 80)
        for approach, avg in approach_avg.items():
            print(f"{approach:20s}: {avg:.2f}%")

        return df

    def run_comparison(self):
        """Run complete comparison"""
        print("=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)

        print("\n📂 Loading results...")
        results = self.load_results()
        if not results:
            print("❌ No results found! Train models first.")
            return
        print(f"✅ Found {len(results)} models")

        print("\n📊 Creating visualizations...")
        self.create_comparison_plot(results)
        approach_avg = self.create_approach_comparison(results)
        self.create_summary_table(results, approach_avg)

        print("\n" + "=" * 60)
        print("✅ COMPARISON COMPLETE!")
        print("=" * 60)
        print(f"\nCheck results in: {self.results_dir}")


def main():
    comparator = ModelComparison()
    comparator.run_comparison()


if __name__ == "__main__":
    main()

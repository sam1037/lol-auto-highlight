import argparse
import sys
import logging
from pathlib import Path

# Add src to path
script_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(script_dir.parent / "src"))

from visualization import plot_feature_analysis, print_statistics

logging.basicConfig(level=logging.INFO, format='%(message)s')

def main():
    parser = argparse.ArgumentParser(description="Visualize extracted CV features")
    parser.add_argument('input', type=str, help='Path to cv_features.json')
    parser.add_argument('--output', '-o', type=str, default='outputs/analysis_plot.png', help='Output image path')
    parser.add_argument('--no-show', action='store_true', help='Do not open plot window')
    
    args = parser.parse_args()
    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        return

    print_statistics(input_path)
    plot_feature_analysis(input_path, output_path=args.output, show_plot=not args.no_show)

if __name__ == "__main__":
    main()
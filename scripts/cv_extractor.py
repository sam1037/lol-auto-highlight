#!/usr/bin/env python3
"""
Command-line script for the cv_feature_extractor module.

Usage:
    # Basic extraction (no save)
    python cv_extractor.py
    
    # Extract and save to default output
    python cv_extractor.py --save
    
    # Specify custom video and output
    python cv_extractor.py --video data/custom.mp4 --output results/features.json
    
    # Enable debug logging
    python cv_extractor.py --debug
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path so we can import modules
script_dir = Path(__file__).parent.resolve() 
project_root = script_dir.parent              
src_path = project_root / "src"               
sys.path.insert(0, str(src_path))

from cv_feature_extractor import extract_features, save_to_json
from timeseries_processing import process_timeseries

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Extract CV features from League of Legends gameplay video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Extract from default video, don't save
  %(prog)s --save                             # Extract and save to output/cv_features.json
  %(prog)s --video data/test.mp4 --save       # Custom video + save
  %(prog)s -v data/test.mp4 -o test.json      # Custom video + output path
  %(prog)s --debug                            # Enable verbose logging
        """
    )
    
    parser.add_argument(
        '-v', '--video',
        type=str,
        default='data/rumbleVsFiddle3min.mp4',
        help='Path to input video file (default: data/rumbleVsFiddle3min.mp4)'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='output/cv_features.json',
        help='Path to output JSON file (default: output/cv_features.json)'
    )
    
    parser.add_argument(
        '-s', '--save',
        action='store_true',
        help='Save extracted features to JSON file'
    )
    
    parser.add_argument(
        '--no-process',
        action='store_true',
        help='Skip data cleaning and rate calculation (only extract raw features)'
    )
    
    parser.add_argument(
        '-i', '--interval',
        type=float,
        default=1.0,
        help='Sampling interval in seconds (default: 1.0)'
    )
    
    parser.add_argument(
        '-d', '--debug',
        action='store_true',
        help='Enable debug logging'
    )
    
    args = parser.parse_args()
    
    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.info("Debug mode enabled")
    
    # Validate video file exists
    video_path = Path(args.video)
    if not video_path.exists():
        logger.error(f"Video file not found: {video_path}")
        sys.exit(1)
    
    logger.info(f"Starting feature extraction from: {video_path}")
    logger.info(f"Sampling interval: {args.interval}s")
    
    try:
        # Extract features
        features = extract_features(
            video_path=str(video_path),
            sample_interval_sec=args.interval,
            debug=args.debug
        )
        
        logger.info(f"\n✅ Extraction complete!")
        logger.info(f"Total features extracted: {len([k for k in features.keys() if k != 'metadata'])}")
        
        # Process features (clean + calculate rates) unless --no-process
        if not args.no_process:
            features = process_timeseries(features)
            logger.info(f"\n✅ Processing complete!")
        else:
            logger.info("\n⚠️  Skipped data cleaning and rate calculation (--no-process)")
        
        # Print sample data
        logger.info("\n📊 Sample data (first 3 frames):")
        for feature_name, feature_data in features.items():
            if feature_name == "metadata":
                continue
            if "raw" in feature_data:
                sample_frames = sorted(feature_data["raw"].keys())[:3]
                sample_values = [feature_data["raw"][f] for f in sample_frames]
                logger.info(f"  {feature_name} (raw): {dict(zip(sample_frames, sample_values))}")
            
            # Show clean/rates if processed
            if not args.no_process:
                if "clean" in feature_data and feature_data["clean"]:
                    clean_frames = sorted(feature_data["clean"].keys())[:3]
                    clean_values = [feature_data["clean"][f] for f in clean_frames]
                    logger.info(f"  {feature_name} (clean): {dict(zip(clean_frames, clean_values))}")
                
                if "rates" in feature_data and feature_data["rates"]:
                    rate_frames = sorted(feature_data["rates"].keys())[:3]
                    rate_values = [f"{feature_data['rates'][f]:.3f}" for f in rate_frames]
                    logger.info(f"  {feature_name} (rates): {dict(zip(rate_frames, rate_values))}")
        
        # Save if requested
        if args.save:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if save_to_json(features, str(output_path)):
                logger.info(f"\n💾 Features saved to: {output_path}")
                logger.info(f"File size: {output_path.stat().st_size / 1024:.2f} KB")
            else:
                logger.error("Failed to save features to JSON")
                sys.exit(1)
        else:
            logger.info("\n💡 Tip: Use --save to save features to JSON file")
        
    except Exception as e:
        logger.error(f"\n❌ Extraction failed: {e}", exc_info=args.debug)
        sys.exit(1)


if __name__ == "__main__":
    main()

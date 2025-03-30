import argparse
import sys
import subprocess
from pathlib import Path

REQUIRED_PACKAGES = {
    'requests': 'requests>=2.31.0',
    'transformers': 'transformers>=4.30.0',
    'torch': 'torch>=2.0.0'
}

def check_dependencies():
    missing = []
    for package in REQUIRED_PACKAGES:
        try:
            __import__(package)
        except ImportError:
            missing.append(REQUIRED_PACKAGES[package])
    
    if missing:
        print("🚀 Installing missing dependencies...")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)

def create_parser():
    parser = argparse.ArgumentParser(
        prog="memora",
        description="🧠 Memora - Easy LLM Fine-Tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    subparsers = parser.add_subparsers(
        title='commands',
        dest='command',
        required=True
    )

    # Train command
    train_parser = subparsers.add_parser(
        'train',
        help='Start fine-tuning process'
    )
    train_parser.add_argument(
        '--model',
        required=True,
        choices=['llama3', 'mistral', 'gemma'],
        help='Base model to fine-tune'
    )
    train_parser.add_argument(
        '--dataset',
        required=True,
        type=Path,
        help='Path to training dataset (JSON format)'
    )
    train_parser.add_argument(
        '--output',
        type=Path,
        default=Path("./outputs/model"),
        help='Output directory for trained model'
    )
    train_parser.add_argument(
        '--epochs',
        type=int,
        default=3,
        help='Number of training epochs'
    )

    # Docker command
    docker_parser = subparsers.add_parser(
        'docker-build',
        help='Build Docker container'
    )
    docker_parser.add_argument(
        '--gpu',
        action='store_true',
        help='Enable GPU support in container'
    )
    docker_parser.add_argument(
        '--tag',
        default='memora-model',
        help='Docker image tag'
    )

    # List command
    subparsers.add_parser(
        'list',
        help='List available base models'
    )

    return parser

def main():

    check_dependencies()
    
    parser = create_parser()
    args = parser.parse_args()

    if args.command == 'train':
        from .tuner import fine_tune
        fine_tune(
            model_name=args.model,
            dataset_path=args.dataset,
            output_dir=args.output,
            epochs=args.epochs
        )
    elif args.command == 'docker-build':
        from .docker.utils import build_image
        build_image(use_gpu=args.gpu, tag=args.tag)
    elif args.command == 'list':
        print("Available base models:")
        print("- llama3\n- mistral\n- gemma")

if __name__ == "__main__":
    main()
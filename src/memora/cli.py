import argparse
import sys
import subprocess
from pathlib import Path
import importlib.metadata
from typing import Dict, List

REQUIRED_PACKAGES = {
    'requests': '2.31.0',
    'transformers': '4.30.0',
    'torch': '2.0.0',
    'datasets': '2.12.0',
    'peft': '0.4.0',
    'accelerate': '0.21.0',
    'bitsandbytes': '0.40.0',
    'safetensors': '0.3.1',
    'rich': '13.0.0',
    'huggingface-hub': '0.16.0'
}

def check_dependencies():
    """Verifica le dipendenze core"""
    core_packages = {
        'requests': '2.31.0',
        'transformers': '4.30.0',
        'torch': '2.0.0',
        'peft': '0.4.0',
        'huggingface-hub': '0.16.0'
    }
    
    missing = []
    for pkg, version in core_packages.items():
        try:
            installed_version = importlib.metadata.version(pkg)
            if installed_version < version:
                missing.append(f"{pkg}>={version} (installed: {installed_version})")
        except importlib.metadata.PackageNotFoundError:
            missing.append(f"{pkg}>={version} (not installed)")
    
    if missing:
        print("❌ Missing or outdated dependencies:")
        for m in missing:
            print(f"  - {m}")
        print("\nInstall with: pip install --upgrade " + " ".join(missing))
        sys.exit(1)

def create_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser"""
    parser = argparse.ArgumentParser(
        prog="memora",
        description="🧠 Memora - Easy LLM Fine-Tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="For more details, visit https://github.com/yourusername/memora"
    )
    
    subparsers = parser.add_subparsers(
        title='Available commands',
        dest='command',
        required=True,
        metavar="COMMAND"
    )

    # Train command
    train_parser = subparsers.add_parser(
        'train',
        help='Fine-tune a language model'
    )
    train_parser.add_argument(
        '--model',
        required=True,
        choices=['llama3', 'mistral', 'gemma', 'custom'],
        help='Base model to fine-tune'
    )
    train_parser.add_argument(
        '--dataset',
        required=True,
        type=Path,
        help='Path to dataset (JSON/CSV)'
    )
    train_parser.add_argument(
        '--output',
        type=Path,
        default=Path("./output"),
        help='Output directory for trained model'
    )
    train_parser.add_argument(
        '--epochs',
        type=int,
        default=3,
        help='Training epochs'
    )
    train_parser.add_argument(
        '--quantize',
        choices=['4bit', '8bit', 'none'],
        default='4bit',
        help='Quantization method'
    )

    # Docker command
    docker_parser = subparsers.add_parser(
        'docker-build',
        help='Build Docker container'
    )
    docker_parser.add_argument(
        '--gpu',
        action='store_true',
        help='Enable GPU support'
    )
    docker_parser.add_argument(
        '--tag',
        default='memora-model',
        help='Docker image tag'
    )

    # List command
    subparsers.add_parser(
        'list',
        help='List supported base models'
    )

    return parser

def main():
    # Verify dependencies before proceeding
    try:
        check_dependencies()
    except subprocess.CalledProcessError:
        print("❌ Failed to install required packages")
        sys.exit(1)
    
    parser = create_parser()
    args = parser.parse_args()

    if args.command == 'train':
        from .tuner import fine_tune
        try:
            fine_tune(
                model_name=args.model,
                dataset_path=args.dataset,
                output_dir=args.output,
                epochs=args.epochs,
                quantize=args.quantize
            )
        except Exception as e:
            print(f"❌ Training failed: {str(e)}")
            sys.exit(1)
            
    elif args.command == 'docker-build':
        from .docker.utils import build_image
        build_image(use_gpu=args.gpu, tag=args.tag)
        
    elif args.command == 'list':
        from rich.console import Console
        from rich.table import Table
        
        console = Console()
        table = Table(title="Supported Models")
        table.add_column("Name", style="cyan")
        table.add_column("Recommended VRAM", style="magenta")
        
        models = {
            "llama3": "24GB",
            "mistral": "16GB", 
            "gemma": "16GB"
        }
        
        for model, vram in models.items():
            table.add_row(model, vram)
            
        console.print(table)

if __name__ == "__main__":
    main()
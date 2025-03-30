import argparse
from pathlib import Path
from .tuner import fine_tune
from .utils import show_progress

def create_parser():
    parser = argparse.ArgumentParser(prog="memora", description="🧠 Memora - Train Smarter, Not Harder.")
    
    subparsers = parser.add_subparsers(dest='command', required=True)

    train_parser = subparsers.add_parser('train', help='Start fine-tuning')
    train_parser.add_argument('--model', required=True, help="Model name (e.g. 'llama3')")
    train_parser.add_argument('--dataset', required=True, help="Path to dataset JSON")
    train_parser.add_argument('--output', default="./outputs/model", help="Output directory")
    
    subparsers.add_parser('list', help='List available models')
    
    return parser

def main():
    parser = argparse.ArgumentParser(description="Memora - Train Smarter, Not Harder.")
    
    subparsers = parser.add_subparsers(dest='command', required=True)

    train_parser = subparsers.add_parser('train', help='Fine-tune your LLM model with the --train-- command!')
    train_parser.add_argument('--model', required=True, help='Name of the model (es: llama3)')
    train_parser.add_argument('--dataset', required=True, help='Dataset path')
    docker_parser = subparsers.add_parser('docker-build')
    docker_parser.add_argument('--gpu', action='store_true', help='Enable the GPU (if exists)')

    subparsers.add_parser('list', help='List of all the available models')

    args = parser.parse_args()

    if args.command == 'train':
        from .tuner import fine_tune
        fine_tune(model_name=args.model, dataset_path=args.dataset)
    elif args.command == 'list':
        print("Available models (for this version): llama3, mistral, gemma")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
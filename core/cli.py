import click
from rich.console import Console

console = Console()

@click.command()
@click.option("--model", default="llama3", help="Modello Ollama da fine-tunare")
def finetune(model):
    console.print(f"[bold]🔧 Inizio fine-tuning per {model}...[/bold]")
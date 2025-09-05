import click
from .infer import predict


@click.group()
def cli():
	pass


@cli.command()
@click.option('--image', required=True, type=click.Path(exists=True))
@click.option('--weights', required=True, type=click.Path(exists=True))
@click.option('--report', required=False, type=click.Path(exists=True))
@click.option('--image_size', default=224, show_default=True)
def predict_cmd(image, weights, report, image_size):
	res = predict(image, weights, image_size=image_size, report=report)
	click.echo(res)


if __name__ == '__main__':
	cli()

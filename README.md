# Concept Classifier Model

## Getting started

Install dependencies:

```bash
pip install -r requirements.txt
```

## Hyperparameters study

The script [hyperparameters.py](scripts/hyperparameters.py) searches a given space of
hyperparameters to find the best combination. It takes a while to finish and it is best
to run on GPUs. It can be run as follows:

```bash
python scripts/hyperparameters.py
```

## Notebook

Once the optimal hyperparameters have been found, model can be trained using the
notebook [entrainement_modeles_concepts.ipynb](entrainement_modeles_concepts.ipynb).

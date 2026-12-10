# Ada-ML/MM

Adaptive machine-learning/molecular-mechanics MD using MACE, LAMMPS and PACMAN charge prediction.

## Contents

- `engines/subtractive/`: subtractive MD engine.
- `engines/additive/`: additive MD engine.
- `PACMAN-charge-public-release/`: PACMAN interface, model code and element features.

## Installation

Python 3.10 or later is required. From the repository root:

```bash
python -m pip install -r requirements-ml.txt
python -m pip install -r PACMAN-charge-public-release/requirements.txt
```

Install a compatible LAMMPS Python/shared library separately and select a PyTorch build suitable for your CPU/CUDA environment.

## Usage

Supply the system structure, matching force-field parameters, MACE model and matching PACMAN checkpoint/normalizer separately. Set model paths in your shell (Bash example):

```bash
export PACMAN_ROOT="$(pwd)/PACMAN-charge-public-release"
export MACE_MODEL_PATH=/path/to/mace.model
export PMCHARGE_MODEL_PATH=/path/to/ddec.pth
export PMCHARGE_NORMALIZER_PATH=/path/to/ddec.pkl
```

Set input paths, atom types, region boundaries and MD settings in the selected engine's `config.py`. Use absolute input paths, then launch that engine:

```bash
cd engines/subtractive
python main.py
```

For the additive engine, use `engines/additive` instead. Each engine contains the supporting modules required by its `main.py`.

The PACMAN MD interface initializes a fresh GCN encoder on each prediction; its output depends on the PyTorch random-number state.

## License

No project-wide license has been specified for Ada-ML/MM. Bundled PACMAN components retain their [MIT license](PACMAN-charge-public-release/LICENSE); other third-party code retains its original license notices.

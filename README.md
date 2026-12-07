# CoV_manuscript

Analysis code and data for the PITCH coronavirus serology study.

## Usage

### Conda

```bash
git clone https://github.com/atomiclaboratory/CoV_manuscript.git
cd CoV_manuscript
conda env create -f environment.yml
conda activate cov-manuscript
python run_pipeline.py
```

### Pip

```bash
git clone https://github.com/atomiclaboratory/CoV_manuscript.git
cd CoV_manuscript
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

Outputs are written to `output/`.

## Contact

- aTomic Lab (https://atomic-lab.org)
- Ivan Tomic (ivan@atomic-lab.org)

## License

MIT License. See [LICENSE](LICENSE).

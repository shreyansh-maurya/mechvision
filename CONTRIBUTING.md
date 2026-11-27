# Contributing to MechVision

We welcome contributions! Please follow these guidelines.

## Development Setup

```bash
git clone https://github.com/shreyansh-maurya/mechvision.git
cd mechvision
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
mechvision/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── mechvision/         # Core library
│   ├── __init__.py
│   ├── processor.py    # Video processing
│   ├── segment.py      # SAM segmentation
│   ├── tracker.py      # Part tracking
│   ├── fitter.py       # Joint fitting
│   └── exporter.py     # URDF/MJCF export
├── tests/              # Unit tests
└── assets/             # Images, demos
```

## Code Style

- Follow PEP 8
- Use type hints where possible
- Write docstrings for public functions

## License

MIT
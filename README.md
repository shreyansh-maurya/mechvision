# MechVision 🎯

> Generate robot-ready 3D models from everyday object videos

MechVision is an AI-powered tool that converts video recordings of articulated objects into verified URDF/MJCF simulation models for robotics applications.

## Overview

MechVision automatically:
- 📹 Analyzes video of mechanical objects
- 🔍 Segments and tracks individual parts
- ⚙️ Extracts joint parameters (hinges, sliders, chains)
- 🤖 Generates ready-to-use robot simulation files
- ✅ Verifies accuracy through physics replay

## Use Cases

- **Robotic Manipulation** - Create digital twins of real objects for robot training
- **VR/AR Development** - Convert physical objects into virtual environments
- **Industrial Automation** - Rapid prototyping of assembly line components
- **Educational Robots** - Generate training scenarios from everyday objects

## Quick Start

```bash
# Clone the repository
git clone https://github.com/shreyansh-maurya/mechvision.git
cd mechvision

# Install dependencies
pip install -r requirements.txt

# Run the showcase app
streamlit run app.py
```

## Demo Objects

| Object | Type | Status |
|--------|------|--------|
| MacBook Pro | Lid Hinge | ✅ Complete |
| Office Cabinet | Drawer Slide | ✅ Complete |
| Microwave | Door Hinge | ✅ Complete |
| Scissors | Articulated | 🔄 Processing |

## Tech Stack

- **Computer Vision**: SAM 3.1, OpenCV
- **AI Processing**: Meta Muse Spark, Transformer models
- **Simulation**: MuJoCo, PyBullet
- **UI**: Streamlit, Three.js
- **Backend**: Python 3.12, FastAPI

## Gallery

![Demo](assets/demo.gif)

View live demos at: [mechvision.streamlit.app](#)

## Team

- **Shreyansh Maurya** - Lead Developer
- **Your Teammate** - Computer Vision
- **Your Teammate** - UI/UX Design
- **Your Teammate** - Presentation

## License

MIT License

---

*Built with inspiration from Video2URDF project*
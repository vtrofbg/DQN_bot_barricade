## About

Designed and implemented Deep Q-Network(DQN) reinforcement learning agent with Python,<BR>
integrated it with Barricade 9x9 WEB game, covered with unit and integration tests.

## Installation

Made with Python 3.12

```
python -m venv .venv
.\.venv\Scripts\Activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
```

`requirements.txt` asumes hardvare support of CUDA (`torch==2.10.0+cu130`). 

If CUDA not available, regular PyTorch build can be used with args `--device cpu`.

## How to run

Start with:

```powershell
python app.py
```
Without pre-trained model piked, bot would use random legal moves or barricades. <BR>
To choose specific pre-trained model:

```powershell
python app.py --checkpoint models/barricade_dqn.pt --device auto
```

### Sign-In credentials

```powershell
$env:BARRICADE_USERNAME = "your-username"
$env:BARRICADE_PASSWORD = "your-password"
python app.py
```

## Train own model

```powershell
python ml_cli.py train --episodes 300 --device cuda --checkpoint models/barricade_dqn_v123.pt
```

## Tests

```powershell
python -m unittest discover -s tests -v
```
# Student starter files

Read the project description on the assignment platform. There is no GPU/CPU restriction.

For each algorithm, submit a self-contained folder:
   
    Group_01/
      report.pdf
      Algorithm_A/
        agent.py
        train.py
        requirements.txt
        ...trained model assets and any helper files...
      Algorithm_B/
        agent.py
        train.py
        requirements.txt
        ...trained model assets and any helper files...

Use descriptive algorithm folder names with letters/numbers/underscores/hyphens.
Copy and implement the supplied agent.py in each folder. Keep Agent(), reset(seed)
and predict(observation) unchanged. Use relative paths based on MODEL_DIR for
weights and other assets. No network, downloads, manual interaction or training
should be needed when the submitted model is executed. Include all dependencies,
Python version, and special hardware/setup instructions (if any) in your submission.
The validator is not part of the algorithm folder; keep it outside the submission.

Install the common environment in your own Python 3.11 or 3.12 environment:
    
    python -m pip install swig
    python -m pip install -r environment.txt

SWIG may require its executable on PATH and a C/C++ compiler if Box2D is built
from source. If pip cannot build Box2D, install SWIG via your OS package manager
and retry; alternatively try installing box2d-py==2.3.5 with --no-build-isolation
after installing setuptools and wheel. Install the algorithm-specific requirements as needed. Keep Gymnasium
1.2.2, pygame 2.6.1 and Box2D 2.3.5 (installed by the Gymnasium extra).
Run this separately in each algorithm's Python environment:

    python validate.py Group_01/Algorithm_A
    python validate.py Group_01/Algorithm_B

Use the same continuous action space for final inference regardless of how you
train (e.g. map discrete decisions to valid continuous actions). Internal feature
extraction is allowed. Your model receives standard RGB observations only.
The instructor records the track and trajectory independently for the videos;
your code does not need to produce a video.

Validation checks interface compatibility; it does not certify model quality.

# Autonomous Car Racing

Due December 29, 2026 11:59 PM • Multiple submissions allowed

## Instructions

Group size: 3 students

## Objective

Develop, train, and compare two different machine learning algorithms to autonomously drive a car in the Gymnasium CarRacing-v3 environment.

Groups are free to choose their algorithms. However, groups should coordinate their choices to minimize overlap between groups whenever possible.

## Environment

- Game: Gymnasium CarRacing-v3
- Gymnasium version: 1.2.2
- Continuous action space and standard RGB observations.
- Feature extraction and preprocessing are permitted.
- There are no hardware restrictions.

Documentation: https://gymnasium.farama.org/environments/box2d/car_racing/

## Experimental Evaluation

Compare the two algorithms in terms of:

- Training time.
- Inference time.
- Learning curves (where applicable).
- Racing performance on previously unseen tracks.

Both algorithms must be evaluated under identical testing conditions. Report the cumulative reward, track completion percentage, hardware specifications, training budget, and data collection time (if applicable).

## Deliverables

- Training and inference source code for both algorithms.
- Both trained models and their software and hardware requirements, organized in separate folders.
- Each model must implement the provided `agent.py` interface and pass the supplied `validate.py` script. Models must run without retraining.
- A two page report describing both algorithms, experimental results, and their comparison.

## Final Competition

Both trained agents from each group will be evaluated independently on the same three previously unseen racing tracks. Their recorded trajectories will be combined into videos showing all cars racing together.

The competition is purely for entertainment, and its results will not affect project grades.

# SlimSat Autonomous Docking Software
This project contains software for an autonomous docking software for a CubeSat approximately 1u x 1u c 1cm. This README is my current technical brief/overview.

## Overview
This program trains a neural network policy to fly a small observational satellite to a second, larger satellite in low Earth orbit. After it corrects its attitude and velocity errors, it proceeds to dock. Training runs entirely in a physics simulation written in JAX, training occurs across thousands of episodes that can be run in parallel on a GPU.
## Problem
This simulation creates some assumptions, which is necessary for its completion. The Chaser, or SlimSat, weighs 1.2kg, 0.01m^2 drag/SRP area. The MDU, or main-docking-unit, is 4.0kg and is physically passive. The program assumes an orbit of 550 km altitude, and is eccentrically circular. The simulation finally assumes that it has access to a 0.05N cold-gas thruster with 0.1kg of propellant available to use.
The program then places the SlimSat a few meters to a few tens of meters from the target with a small error of relative velocity and attitude. The program then must fix the error, close the distance, align with docking, and dock within its fuel budget.
## End-to-end workflow
The simulation basically follows this simple loop:
1. Observe. This stage creates a 39-dimensional observation of the relative state (with sensor noise)
2. Decide. An LSTM policy outputs five numbers [-1,1].
3. Constrain. Turns the outputted numbers into a waypoint, corridor radius, and speed limit.
4. Track. A PD controller computes the thrust commands to reach a waypoints.
5. Apply with lag. This creates a simulated latency for realism.
6. Propagation. Both spacecraft are integrated forward one second under orbital perturbances.
7. Score. Compute reward and test the curriculum success condition.
8. Learn. This final step runs after full episodes are collected, it updates the PPO policy, then evaluates and advances the curriculum when the agent passes.
Here is a more complex overview image that I created on a free diagram software.
<img width="2700" height="5448" alt="Diagram" src="https://github.com/user-attachments/assets/a0ad504e-7ebb-40e7-8b87-1eba13a7c03e" />
## Simulation Summary
Both space craft run on an Earth-centered inertial
 frame. motion is not linearly produced, instead it is physics based on 2 body gravity, J2 oblateness, atmospheric drag with a co rotating atmosphere, solar radiation pressure with simulation moon eclipse detection, and lunar third body gravity.
This program integrates using an adaptive Dormand-Prince 5(4) with a fixed maximum of 24 substeps per second, this compiles efficiently under JAX. 
Attitude is modeled as pitch and yaw only, this is ran by a PD controller with a rate limit of 0.087 rad/s.
This program, no matter how realistic, will run into fidelity limits. We use a NASA program to simulation atmospheric density, this analytical approximation uses NRLMSISE-00 which is valid for the operating altitude the program uses. Also, the sun direction is fixed and the moon follows a circular equatorial orbit. There is no contact planes, plume impingement, propellant slosh or flexible-body model. I omitted these due to a few factors, I believe the value added would be diminishing and would add far more training time than what it is worth.

## Force models
Each spacecraft's acceleration is the sum of these following terms below plus its own thrust divided by its mass.

Gravity:
$$
\mathbf{a}_{\text{grav}} = -\frac{\mu}{r^3}\mathbf{r} + \frac{3}{2}\frac{J_2 \mu R_E^2}{r^5}\left(x\left(\frac{5z^2}{r^2}-1\right),\, y\left(\frac{5z^2}{r^2}-1\right),\, z\left(\frac{5z^2}{r^2}-3\right)\right)
$$

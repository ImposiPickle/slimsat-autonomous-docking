# SlimSat Autonomous Docking Software
This project contains software for an autonomous docking software for a CubeSat approximately 1u x 1u c 1cm. This README is my current technical brief/overview.

## Overview
This program trains a neural network policy to fly a small observational satellite to a second, larger satellite in low Earth orbit. After it corrects its attitude and velocity errors, it proceeds to dock. Training runs entirely in a physics simulation written in JAX, training occurs across thousands of episodes that can be run in parallel on a GPU.
## Problem
This simulation creates some assumptions, which is necessary for its completion. The Chaser, or SlimSat, weighs 1.2kg, 0.01m^2 drag/SRP area. The MDU, or main-docking-unit, is 4.0kg and is physically passive. The program assumes an orbit of 550 km altitude, and is eccentrically circular. The simulation finally assumes that it has access to a 0.05N cold-gas thruster with 0.1kg of propellant available to use.

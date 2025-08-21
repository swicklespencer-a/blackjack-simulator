# Blackjack Strategy & Statistical Analysis Tool

Blackjack strategy system with card counting, Monte Carlo simulation, and Kelly Criterion betting optimization.

## Features

### Core Capabilities
- **4 Card Counting Systems**: Hi-Lo, KO (Knock-Out), Omega II, and Zen Count
- **400+ Game Scenarios**: Complete decision trees for all possible hand combinations
- **Monte Carlo Validation**: Statistical proof of strategies across 100,000+ hands
- **Kelly Criterion**: Optimal bet sizing based on mathematical advantage
- **95% Confidence Intervals**: Rigorous statistical validation of results
- **Real-time Strategy Advisor**: Instant optimal play recommendations

## Performance Metrics

Based on 100,000+ hand simulations:
- **Random Play**: -2.1% house edge
- **Basic Strategy**: -0.5% house edge
- **Card Counting**: +1.5% player advantage
- **Sharpe Ratio**: 0.8+ (risk-adjusted returns)
- **Hourly Rate**: $15-30 at $25 base bet

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/blackjack-simulator.git
cd blackjack-simulator

# Install dependencies
pip3 install numpy
```

### Running the Program

```bash
python3 blackjack_simulator.py
```

## Guide

### Main Menu Options

1. **Start New Session** - Initialize counting system and game parameters
2. **Input Cards** - Track cards and maintain running count
3. **Strategy Advisor** - Get optimal play recommendations
4. **Kelly Betting Advisor** - Calculate optimal bet sizes
5. **Monte Carlo Simulation** - Run statistical validations
6. **Practice Mode** - Train your skills
7. **View Strategy Tables** - Reference basic strategy charts
8. **Show Statistics** - Review session performance

## Author

Spencer Swickle
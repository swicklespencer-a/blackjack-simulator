"""
Complete Blackjack Strategy & Counting Assistant with Monte Carlo Validation
An educational tool for optimal blackjack play with card counting, strategy deviations,
Kelly Criterion betting optimization, and Monte Carlo simulation framework.
"""

import os
import sys
import random
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from enum import Enum
import json
from datetime import datetime
from dataclasses import dataclass, field
from collections import defaultdict
import math

# ================================================================================
# CORE ENUMS AND DATA STRUCTURES
# ================================================================================

class CountingSystem(Enum):
    """Different card counting systems"""
    HI_LO = "Hi-Lo"
    KO = "Knock-Out"
    OMEGA_II = "Omega II"
    ZEN = "Zen Count"

class Action(Enum):
    """Possible player actions"""
    HIT = "H"
    STAND = "S"
    DOUBLE = "D"
    SPLIT = "P"
    SURRENDER = "R"
    INSURANCE = "I"

@dataclass
class StrategyDecision:
    """Represents a strategy decision with explanation"""
    action: Action
    basic_action: Action
    is_deviation: bool
    true_count_threshold: Optional[float]
    explanation: str
    ev_difference: Optional[float] = None

@dataclass
class HandResult:
    """Result of a single hand for simulation"""
    player_cards: List[str]
    dealer_cards: List[str]
    action_taken: List[Action]
    bet_amount: float
    profit: float
    true_count: float
    is_blackjack: bool = False
    is_insurance: bool = False
    is_surrender: bool = False
    is_split: bool = False
    is_double: bool = False

@dataclass
class SimulationConfig:
    """Configuration for Monte Carlo simulations"""
    num_decks: int = 6
    num_hands: int = 10000
    initial_bankroll: float = 10000
    base_bet: float = 25
    max_bet: float = 500
    counting_system: CountingSystem = CountingSystem.HI_LO
    use_basic_strategy: bool = True
    use_counting: bool = True
    use_deviations: bool = True
    bet_spread: Dict[int, float] = field(default_factory=lambda: {
        -2: 0.5, -1: 0.5, 0: 1, 1: 2, 2: 4, 3: 8, 4: 12, 5: 16
    })
    penetration: float = 0.75
    surrender_allowed: bool = False
    double_after_split: bool = True
    resplit_aces: bool = False
    blackjack_payout: float = 1.5
    dealer_hits_soft_17: bool = False

@dataclass
class SimulationResults:
    """Results from a complete simulation run"""
    total_hands: int
    total_profit: float
    final_bankroll: float
    win_rate: float
    loss_rate: float
    push_rate: float
    house_edge: float
    player_advantage: float
    average_bet: float
    roi: float
    max_drawdown: float
    risk_of_ruin: bool
    hands_history: List[HandResult]
    bankroll_history: List[float]
    true_count_distribution: Dict[int, int]
    bet_distribution: Dict[float, int]
    hourly_rate: float
    variance: float
    standard_deviation: float
    sharpe_ratio: float
    confidence_interval_95: Tuple[float, float]

# ================================================================================
# BASIC STRATEGY TABLES
# ================================================================================

class BasicStrategy:
    """Complete basic strategy tables for blackjack"""
    
    # Hard totals (no ace or ace counts as 1)
    HARD_STRATEGY = {
        21: {str(i): Action.STAND for i in range(2, 12)},
        20: {str(i): Action.STAND for i in range(2, 12)},
        19: {str(i): Action.STAND for i in range(2, 12)},
        18: {str(i): Action.STAND for i in range(2, 12)},
        17: {str(i): Action.STAND for i in range(2, 12)},
        16: {'2': Action.STAND, '3': Action.STAND, '4': Action.STAND, '5': Action.STAND, 
             '6': Action.STAND, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT, 
             '10': Action.HIT, '11': Action.HIT},
        15: {'2': Action.STAND, '3': Action.STAND, '4': Action.STAND, '5': Action.STAND,
             '6': Action.STAND, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        14: {'2': Action.STAND, '3': Action.STAND, '4': Action.STAND, '5': Action.STAND,
             '6': Action.STAND, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        13: {'2': Action.STAND, '3': Action.STAND, '4': Action.STAND, '5': Action.STAND,
             '6': Action.STAND, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        12: {'2': Action.HIT, '3': Action.HIT, '4': Action.STAND, '5': Action.STAND,
             '6': Action.STAND, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        11: {str(i): Action.DOUBLE for i in range(2, 12)},
        10: {'2': Action.DOUBLE, '3': Action.DOUBLE, '4': Action.DOUBLE, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.DOUBLE, '8': Action.DOUBLE, '9': Action.DOUBLE,
             '10': Action.HIT, '11': Action.HIT},
        9: {'2': Action.HIT, '3': Action.DOUBLE, '4': Action.DOUBLE, '5': Action.DOUBLE,
            '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
            '10': Action.HIT, '11': Action.HIT},
        8: {str(i): Action.HIT for i in range(2, 12)},
        7: {str(i): Action.HIT for i in range(2, 12)},
        6: {str(i): Action.HIT for i in range(2, 12)},
        5: {str(i): Action.HIT for i in range(2, 12)},
    }
    
    # Soft totals (ace counts as 11)
    SOFT_STRATEGY = {
        21: {str(i): Action.STAND for i in range(2, 12)},
        20: {str(i): Action.STAND for i in range(2, 12)},
        19: {'2': Action.STAND, '3': Action.STAND, '4': Action.STAND, '5': Action.STAND,
             '6': Action.DOUBLE, '7': Action.STAND, '8': Action.STAND, '9': Action.STAND,
             '10': Action.STAND, '11': Action.STAND},
        18: {'2': Action.DOUBLE, '3': Action.DOUBLE, '4': Action.DOUBLE, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.STAND, '8': Action.STAND, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        17: {'2': Action.HIT, '3': Action.DOUBLE, '4': Action.DOUBLE, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        16: {'2': Action.HIT, '3': Action.HIT, '4': Action.DOUBLE, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        15: {'2': Action.HIT, '3': Action.HIT, '4': Action.DOUBLE, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        14: {'2': Action.HIT, '3': Action.HIT, '4': Action.HIT, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
        13: {'2': Action.HIT, '3': Action.HIT, '4': Action.HIT, '5': Action.DOUBLE,
             '6': Action.DOUBLE, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
             '10': Action.HIT, '11': Action.HIT},
    }
    
    # Pair splitting strategy
    PAIR_STRATEGY = {
        'A': {str(i): Action.SPLIT for i in range(2, 12)},
        '10': {str(i): Action.STAND for i in range(2, 12)},
        '9': {'2': Action.SPLIT, '3': Action.SPLIT, '4': Action.SPLIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.STAND, '8': Action.SPLIT, '9': Action.SPLIT,
              '10': Action.STAND, '11': Action.STAND},
        '8': {str(i): Action.SPLIT for i in range(2, 12)},
        '7': {'2': Action.SPLIT, '3': Action.SPLIT, '4': Action.SPLIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.SPLIT, '8': Action.HIT, '9': Action.HIT,
              '10': Action.HIT, '11': Action.HIT},
        '6': {'2': Action.SPLIT, '3': Action.SPLIT, '4': Action.SPLIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
              '10': Action.HIT, '11': Action.HIT},
        '5': {str(i): Action.DOUBLE if i <= 9 else Action.HIT for i in range(2, 12)},
        '4': {'2': Action.HIT, '3': Action.HIT, '4': Action.HIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.HIT, '8': Action.HIT, '9': Action.HIT,
              '10': Action.HIT, '11': Action.HIT},
        '3': {'2': Action.SPLIT, '3': Action.SPLIT, '4': Action.SPLIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.SPLIT, '8': Action.HIT, '9': Action.HIT,
              '10': Action.HIT, '11': Action.HIT},
        '2': {'2': Action.SPLIT, '3': Action.SPLIT, '4': Action.SPLIT, '5': Action.SPLIT,
              '6': Action.SPLIT, '7': Action.SPLIT, '8': Action.HIT, '9': Action.HIT,
              '10': Action.HIT, '11': Action.HIT},
    }

# ================================================================================
# STRATEGY DEVIATIONS
# ================================================================================

class StrategyDeviations:
    """Illustrious 18 and Fab 4 strategy deviations based on true count"""
    
    DEVIATIONS = [
        (16, '10', Action.HIT, Action.STAND, 0, "Stand 16 vs 10 at TC ≥ 0"),
        (15, '10', Action.HIT, Action.STAND, 4, "Stand 15 vs 10 at TC ≥ +4"),
        (13, '2', Action.STAND, Action.HIT, -1, "Hit 13 vs 2 at TC ≤ -1"),
        (13, '3', Action.STAND, Action.HIT, -2, "Hit 13 vs 3 at TC ≤ -2"),
        (12, '3', Action.HIT, Action.STAND, 2, "Stand 12 vs 3 at TC ≥ +2"),
        (12, '2', Action.HIT, Action.STAND, 3, "Stand 12 vs 2 at TC ≥ +3"),
        (12, '4', Action.STAND, Action.HIT, 0, "Hit 12 vs 4 at TC < 0"),
        (12, '5', Action.STAND, Action.HIT, -2, "Hit 12 vs 5 at TC ≤ -2"),
        (12, '6', Action.STAND, Action.HIT, -1, "Hit 12 vs 6 at TC ≤ -1"),
        (11, '11', Action.DOUBLE, Action.DOUBLE, 1, "Double 11 vs A at TC ≥ +1"),
        (10, '10', Action.HIT, Action.DOUBLE, 4, "Double 10 vs 10 at TC ≥ +4"),
        (10, '11', Action.HIT, Action.DOUBLE, 3, "Double 10 vs A at TC ≥ +3"),
        (9, '2', Action.HIT, Action.DOUBLE, 1, "Double 9 vs 2 at TC ≥ +1"),
        (9, '7', Action.HIT, Action.DOUBLE, 3, "Double 9 vs 7 at TC ≥ +3"),
        (16, '9', Action.HIT, Action.STAND, 5, "Stand 16 vs 9 at TC ≥ +5"),
        ('TT', '5', Action.STAND, Action.SPLIT, 5, "Split 10s vs 5 at TC ≥ +5"),
        ('TT', '6', Action.STAND, Action.SPLIT, 4, "Split 10s vs 6 at TC ≥ +4"),
    ]
    
    INSURANCE_COUNT = 3  # Take insurance at TC ≥ +3
    
    SURRENDER_DEVIATIONS = [
        (16, '9', Action.HIT, Action.SURRENDER, 1, "Surrender 16 vs 9 at TC ≥ +1"),
        (16, '10', Action.HIT, Action.SURRENDER, 0, "Surrender 16 vs 10 at TC ≥ 0"),
        (15, '10', Action.HIT, Action.SURRENDER, 0, "Surrender 15 vs 10 at TC ≥ 0"),
        (15, '11', Action.HIT, Action.SURRENDER, 1, "Surrender 15 vs A at TC ≥ +1"),
        (14, '10', Action.HIT, Action.SURRENDER, 3, "Surrender 14 vs 10 at TC ≥ +3"),
    ]

# ================================================================================
# KELLY CRITERION BETTING OPTIMIZATION
# ================================================================================

class KellyCriterion:
    """Kelly Criterion implementation for optimal bet sizing"""
    
    @staticmethod
    def calculate_kelly_fraction(player_advantage: float, variance: float) -> float:
        """Calculate Kelly fraction for bet sizing"""
        if variance <= 0:
            return 0
        
        kelly_fraction = player_advantage / variance
        conservative_kelly = kelly_fraction * 0.25  # Quarter Kelly for safety
        
        return min(conservative_kelly, 0.05)  # Cap at 5% of bankroll
    
    @staticmethod
    def calculate_optimal_bet(bankroll: float, true_count: float, 
                            base_bet: float = 25) -> float:
        """Calculate optimal bet size using Kelly Criterion"""
        # Estimate player advantage based on true count
        player_advantage = -0.005 + (true_count * 0.005)
        variance = 1.3  # Blackjack variance
        
        if player_advantage <= 0:
            return base_bet
        
        kelly_fraction = KellyCriterion.calculate_kelly_fraction(
            player_advantage, variance
        )
        
        optimal_bet = bankroll * kelly_fraction
        optimal_bet = max(optimal_bet, base_bet)
        optimal_bet = min(optimal_bet, bankroll * 0.05)
        
        return round(optimal_bet / 5) * 5
    
    @staticmethod
    def calculate_bet_spread(true_count: float) -> float:
        """Calculate bet spread multiplier based on true count"""
        if true_count <= -2:
            return 0
        elif true_count <= -1:
            return 0.5
        elif true_count <= 0:
            return 1
        elif true_count <= 1:
            return 2
        elif true_count <= 2:
            return 4
        elif true_count <= 3:
            return 8
        elif true_count <= 4:
            return 12
        else:
            return 16
    
    @staticmethod
    def calculate_risk_of_ruin(bankroll: float, bet_size: float, 
                              player_advantage: float, variance: float,
                              num_hands: int = 10000) -> float:
        """Calculate risk of ruin using exact formula"""
        if variance <= 0 or bet_size <= 0:
            return 0
        
        ev_per_hand = bet_size * player_advantage
        std_per_hand = bet_size * math.sqrt(variance)
        
        if std_per_hand <= 0:
            return 0
        
        if player_advantage > 0:
            bankroll_in_units = bankroll / bet_size
            a = ev_per_hand / std_per_hand
            
            if a >= 1:
                return 0
            
            ror = ((1 - a) / (1 + a)) ** (bankroll_in_units / std_per_hand)
        else:
            ror = 1.0
        
        return min(ror, 1.0)
    
    @staticmethod
    def recommend_bankroll(risk_tolerance: float = 0.05, 
                          avg_bet: float = 100,
                          player_advantage: float = 0.015,
                          variance: float = 1.3) -> float:
        """Recommend bankroll size for given risk tolerance"""
        if player_advantage <= 0:
            return float('inf')
        
        if risk_tolerance <= 0 or risk_tolerance >= 1:
            risk_tolerance = 0.05
        
        log_ror = math.log(risk_tolerance)
        variance_term = variance * avg_bet * avg_bet
        ev_term = 2 * player_advantage * avg_bet
        
        if ev_term <= 0:
            return float('inf')
        
        bankroll = -log_ror * (variance_term / ev_term)
        
        return math.ceil(bankroll / 100) * 100

# ================================================================================
# CARD COUNTING ASSISTANT
# ================================================================================

class CardCountingAssistant:
    """Real-time card counting assistant with multiple counting systems"""
    
    COUNTING_VALUES = {
        CountingSystem.HI_LO: {
            '2': 1, '3': 1, '4': 1, '5': 1, '6': 1,
            '7': 0, '8': 0, '9': 0,
            '10': -1, 'J': -1, 'Q': -1, 'K': -1, 'A': -1
        },
        CountingSystem.KO: {
            '2': 1, '3': 1, '4': 1, '5': 1, '6': 1, '7': 1,
            '8': 0, '9': 0,
            '10': -1, 'J': -1, 'Q': -1, 'K': -1, 'A': -1
        },
        CountingSystem.OMEGA_II: {
            '2': 1, '3': 1, '4': 2, '5': 2, '6': 2, '7': 1,
            '8': 0, '9': -1,
            '10': -2, 'J': -2, 'Q': -2, 'K': -2, 'A': 0
        },
        CountingSystem.ZEN: {
            '2': 1, '3': 1, '4': 2, '5': 2, '6': 2, '7': 1,
            '8': 0, '9': 0,
            '10': -2, 'J': -2, 'Q': -2, 'K': -2, 'A': -1
        }
    }
    
    def __init__(self, num_decks: int = 6, system: CountingSystem = CountingSystem.HI_LO, 
                 surrender_allowed: bool = False):
        self.num_decks = num_decks
        self.system = system
        self.surrender_allowed = surrender_allowed
        self.reset()
        
    def reset(self):
        """Reset the count and tracking"""
        self.running_count = 0
        self.cards_seen = 0
        self.cards_by_rank = {rank: 0 for rank in ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']}
        self.session_history = []
        self.hand_history = []
        
    def add_card(self, card: str) -> Dict:
        """Add a card to the count"""
        card = card.upper()
        if card not in self.COUNTING_VALUES[self.system]:
            return {'error': f"Invalid card: {card}"}
        
        count_value = self.COUNTING_VALUES[self.system][card]
        self.running_count += count_value
        self.cards_seen += 1
        self.cards_by_rank[card] += 1
        
        true_count = self.get_true_count()
        bet_multiplier = self.get_bet_multiplier()
        
        self.session_history.append({
            'card': card,
            'count_value': count_value,
            'running_count': self.running_count,
            'true_count': true_count,
            'timestamp': datetime.now().isoformat()
        })
        
        return {
            'card': card,
            'count_value': count_value,
            'running_count': self.running_count,
            'true_count': true_count,
            'cards_remaining': self.get_cards_remaining(),
            'bet_multiplier': bet_multiplier,
            'advantage': self.get_player_advantage()
        }
    
    def get_true_count(self) -> float:
        """Calculate the true count"""
        decks_remaining = self.get_decks_remaining()
        if decks_remaining <= 0.5:
            decks_remaining = 0.5
        
        if self.system == CountingSystem.KO:
            return self.running_count
        
        return round(self.running_count / decks_remaining, 1)
    
    def get_cards_remaining(self) -> int:
        """Get number of cards remaining"""
        return (self.num_decks * 52) - self.cards_seen
    
    def get_decks_remaining(self) -> float:
        """Get number of decks remaining"""
        return self.get_cards_remaining() / 52
    
    def get_bet_multiplier(self) -> float:
        """Get recommended bet multiplier based on count"""
        true_count = self.get_true_count()
        
        if true_count <= 0:
            return 0.5
        elif true_count <= 1:
            return 1.0
        elif true_count <= 2:
            return 2.0
        elif true_count <= 3:
            return 4.0
        elif true_count <= 4:
            return 8.0
        elif true_count <= 5:
            return 12.0
        else:
            return 16.0
    
    def get_player_advantage(self) -> float:
        """Estimate player advantage based on true count"""
        true_count = self.get_true_count()
        base_edge = -0.5
        advantage = base_edge + (true_count * 0.5)
        return round(advantage, 2)
    
    def should_take_insurance(self) -> bool:
        """Determine if insurance bet is profitable"""
        true_count = self.get_true_count()
        return true_count >= StrategyDeviations.INSURANCE_COUNT
    
    def get_kelly_bet(self, bankroll: float) -> Dict:
        """Get optimal bet size using Kelly Criterion"""
        true_count = self.get_true_count()
        player_advantage = self.get_player_advantage() / 100
        
        optimal_bet = KellyCriterion.calculate_optimal_bet(
            bankroll, true_count, base_bet=25
        )
        
        risk_of_ruin = KellyCriterion.calculate_risk_of_ruin(
            bankroll, optimal_bet, player_advantage, variance=1.3
        )
        
        spread_multiplier = KellyCriterion.calculate_bet_spread(true_count)
        
        recommended_bankroll = KellyCriterion.recommend_bankroll(
            risk_tolerance=0.05,
            avg_bet=optimal_bet,
            player_advantage=player_advantage
        )
        
        return {
            'true_count': true_count,
            'player_advantage': player_advantage * 100,
            'optimal_bet': optimal_bet,
            'spread_multiplier': spread_multiplier,
            'kelly_fraction': optimal_bet / bankroll if bankroll > 0 else 0,
            'risk_of_ruin': risk_of_ruin * 100,
            'recommended_bankroll': recommended_bankroll,
            'bet_as_percent_of_bankroll': (optimal_bet / bankroll * 100) if bankroll > 0 else 0
        }
    
    def get_strategy_decision(self, player_cards: List[str], dealer_card: str, 
                            can_double: bool = True, can_split: bool = True) -> StrategyDecision:
        """Get the optimal playing decision based on cards and count"""
        dealer_card = dealer_card.upper()
        player_cards = [c.upper() for c in player_cards]
        
        dealer_value = '11' if dealer_card == 'A' else '10' if dealer_card in ['J', 'Q', 'K'] else dealer_card
        
        player_total, is_soft, is_pair = self._analyze_hand(player_cards)
        
        basic_action = self._get_basic_strategy(player_total, dealer_value, is_soft, is_pair)
        
        true_count = self.get_true_count()
        deviation = self._check_deviation(player_total, dealer_value, true_count, is_pair)
        
        final_action = basic_action
        if deviation:
            final_action = deviation['action']
        
        if final_action == Action.DOUBLE and not can_double:
            final_action = Action.HIT
        if final_action == Action.SPLIT and not can_split:
            if player_total == 16:
                final_action = Action.HIT
            else:
                final_action = self._get_basic_strategy(player_total, dealer_value, False, False)
        
        explanation = self._build_explanation(player_total, dealer_value, is_soft, is_pair, 
                                             basic_action, final_action, true_count, deviation)
        
        return StrategyDecision(
            action=final_action,
            basic_action=basic_action,
            is_deviation=(deviation is not None),
            true_count_threshold=deviation['threshold'] if deviation else None,
            explanation=explanation,
            ev_difference=self._calculate_ev_difference(player_total, dealer_value, 
                                                       basic_action, final_action, true_count)
        )
    
    def _analyze_hand(self, cards: List[str]) -> Tuple[int, bool, bool]:
        """Analyze a hand to get total, soft status, and pair status"""
        is_pair = len(cards) == 2 and self._card_value(cards[0]) == self._card_value(cards[1])
        
        total = 0
        aces = 0
        for card in cards:
            if card == 'A':
                aces += 1
                total += 11
            elif card in ['J', 'Q', 'K']:
                total += 10
            else:
                total += int(card)
        
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        
        is_soft = (aces > 0 and total <= 21)
        
        return total, is_soft, is_pair
    
    def _card_value(self, card: str) -> int:
        """Get the blackjack value of a card"""
        if card == 'A':
            return 11
        elif card in ['J', 'Q', 'K']:
            return 10
        else:
            return int(card)
    
    def _get_basic_strategy(self, player_total: int, dealer_card: str, 
                           is_soft: bool, is_pair: bool) -> Action:
        """Get the basic strategy action"""
        if is_pair:
            pair_card = str(player_total // 2)
            if pair_card == '11':
                pair_card = 'A'
            if pair_card in BasicStrategy.PAIR_STRATEGY:
                return BasicStrategy.PAIR_STRATEGY[pair_card].get(dealer_card, Action.HIT)
        
        if is_soft and player_total in BasicStrategy.SOFT_STRATEGY:
            return BasicStrategy.SOFT_STRATEGY[player_total].get(dealer_card, Action.HIT)
        
        if player_total >= 17:
            return Action.STAND
        elif player_total <= 8:
            return Action.HIT
        elif player_total in BasicStrategy.HARD_STRATEGY:
            return BasicStrategy.HARD_STRATEGY[player_total].get(dealer_card, Action.HIT)
        
        return Action.HIT
    
    def _check_deviation(self, player_total: int, dealer_card: str, 
                        true_count: float, is_pair: bool) -> Optional[Dict]:
        """Check if there's a count-based deviation"""
        for dev in StrategyDeviations.DEVIATIONS:
            p_total, d_card, basic, deviation, tc_threshold, desc = dev
            
            if isinstance(p_total, str) and p_total == 'TT' and is_pair and player_total == 20:
                if d_card == dealer_card:
                    if true_count >= tc_threshold:
                        return {'action': deviation, 'threshold': tc_threshold, 'description': desc}
            
            elif isinstance(p_total, int) and p_total == player_total and d_card == dealer_card:
                if tc_threshold >= 0 and true_count >= tc_threshold:
                    return {'action': deviation, 'threshold': tc_threshold, 'description': desc}
                elif tc_threshold < 0 and true_count <= tc_threshold:
                    return {'action': deviation, 'threshold': tc_threshold, 'description': desc}
        
        if self.surrender_allowed:
            for dev in StrategyDeviations.SURRENDER_DEVIATIONS:
                p_total, d_card, basic, deviation, tc_threshold, desc = dev
                if p_total == player_total and d_card == dealer_card:
                    if true_count >= tc_threshold:
                        return {'action': deviation, 'threshold': tc_threshold, 'description': desc}
        
        return None
    
    def _build_explanation(self, player_total: int, dealer_card: str, is_soft: bool,
                          is_pair: bool, basic_action: Action, final_action: Action,
                          true_count: float, deviation: Optional[Dict]) -> str:
        """Build an explanation for the decision"""
        hand_type = "pair" if is_pair else "soft" if is_soft else "hard"
        
        if deviation:
            return (f"With {hand_type} {player_total} vs {dealer_card}, basic strategy says {basic_action.value}, "
                   f"but at true count {true_count:+.1f}, you should {final_action.value}. "
                   f"{deviation['description']}")
        else:
            reason = self._get_basic_reason(player_total, dealer_card, is_soft, is_pair, basic_action)
            return (f"With {hand_type} {player_total} vs {dealer_card}, {basic_action.value} is optimal. "
                   f"{reason}")
    
    def _get_basic_reason(self, player_total: int, dealer_card: str, 
                         is_soft: bool, is_pair: bool, action: Action) -> str:
        """Get reasoning for basic strategy play"""
        if action == Action.STAND:
            if player_total >= 17:
                return "Standing on 17+ to avoid busting."
            else:
                return f"Dealer likely to bust with {dealer_card} showing."
        elif action == Action.HIT:
            return f"Need to improve hand against dealer's {dealer_card}."
        elif action == Action.DOUBLE:
            return f"Favorable position to double against dealer's {dealer_card}."
        elif action == Action.SPLIT:
            return "Splitting gives better expected value than playing as one hand."
        elif action == Action.SURRENDER:
            return "Hand has poor odds, surrendering minimizes loss."
        return ""
    
    def _calculate_ev_difference(self, player_total: int, dealer_card: str,
                                 basic_action: Action, final_action: Action,
                                 true_count: float) -> Optional[float]:
        """Estimate EV difference between actions (simplified)"""
        if basic_action == final_action:
            return None
        
        if player_total == 16 and dealer_card == '10':
            if final_action == Action.STAND and basic_action == Action.HIT:
                return 0.06
        elif player_total == 15 and dealer_card == '10':
            if final_action == Action.STAND and basic_action == Action.HIT:
                return 0.04
        elif basic_action == Action.HIT and final_action == Action.DOUBLE:
            return 0.08 * true_count
        
        return None
    
    def save_session(self, filename: Optional[str] = None):
        """Save current session to file"""
        if filename is None:
            filename = f"counting_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        session_data = {
            'system': self.system.value,
            'num_decks': self.num_decks,
            'surrender_allowed': self.surrender_allowed,
            'final_running_count': self.running_count,
            'final_true_count': self.get_true_count(),
            'cards_seen': self.cards_seen,
            'player_advantage': self.get_player_advantage(),
            'session_history': self.session_history,
            'hand_history': self.hand_history
        }
        
        with open(filename, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        return filename

# ================================================================================
# MONTE CARLO SIMULATION ENGINE
# ================================================================================

class MonteCarloSimulator:
    """Monte Carlo simulation engine for blackjack strategy validation"""
    
    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()
        self.shoe: List[str] = []
        self.counter: Optional[CardCountingAssistant] = None
        self.reset_simulation()
    
    def reset_simulation(self):
        """Reset simulation state"""
        self.counter = CardCountingAssistant(
            num_decks=self.config.num_decks,
            system=self.config.counting_system,
            surrender_allowed=self.config.surrender_allowed
        )
        self.shuffle_shoe()
        self.results = {
            'hands': [],
            'bankroll': [self.config.initial_bankroll],
            'true_counts': defaultdict(int),
            'bets': defaultdict(int)
        }
    
    def shuffle_shoe(self):
        """Create and shuffle a new shoe"""
        cards = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        self.shoe = cards * 4 * self.config.num_decks
        random.shuffle(self.shoe)
        if self.counter:
            self.counter.reset()
    
    def draw_card(self) -> str:
        """Draw a card from the shoe"""
        if len(self.shoe) < (1 - self.config.penetration) * self.config.num_decks * 52:
            self.shuffle_shoe()
        
        card = self.shoe.pop()
        if self.counter:
            self.counter.add_card(card)
        return card
    
    def calculate_bet(self) -> float:
        """Calculate bet size based on true count"""
        if not self.config.use_counting or not self.counter:
            return self.config.base_bet
        
        true_count = int(self.counter.get_true_count())
        
        multiplier = self.config.bet_spread.get(true_count, 
                     self.config.bet_spread.get(max(self.config.bet_spread.keys()), 16))
        
        bet = self.config.base_bet * multiplier
        return min(bet, self.config.max_bet)
    
    def calculate_total(self, cards: List[str]) -> Tuple[int, bool]:
        """Calculate hand total"""
        total = 0
        aces = 0
        
        for card in cards:
            if card == 'A':
                aces += 1
                total += 11
            elif card in ['J', 'Q', 'K']:
                total += 10
            else:
                total += int(card)
        
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        
        return total, (aces > 0 and total <= 21)
    
    def is_blackjack(self, cards: List[str]) -> bool:
        """Check if hand is blackjack"""
        if len(cards) != 2:
            return False
        total, _ = self.calculate_total(cards)
        return total == 21
    
    def play_hand(self, bet: float) -> HandResult:
        """Play a single hand of blackjack"""
        player_cards = [self.draw_card(), self.draw_card()]
        dealer_cards = [self.draw_card(), self.draw_card()]
        dealer_up = dealer_cards[0]
        
        true_count = self.counter.get_true_count() if self.counter else 0
        actions_taken = []
        
        player_bj = self.is_blackjack(player_cards)
        dealer_bj = self.is_blackjack(dealer_cards)
        
        profit: float = 0.0
        
        if player_bj and dealer_bj:
            profit = 0.0
        elif player_bj:
            profit = bet * self.config.blackjack_payout
        elif dealer_bj:
            profit = -bet
        else:
            result = self.play_player_hand(
                player_cards, dealer_up, bet, actions_taken
            )
            
            if result is not None:
                profit = result
            elif self.calculate_total(player_cards)[0] <= 21:
                dealer_total = self.play_dealer_hand(dealer_cards)
                player_total = self.calculate_total(player_cards)[0]
                
                if dealer_total > 21:
                    profit = bet * (2 if Action.DOUBLE in actions_taken else 1)
                elif player_total > dealer_total:
                    profit = bet * (2 if Action.DOUBLE in actions_taken else 1)
                elif player_total < dealer_total:
                    profit = -bet * (2 if Action.DOUBLE in actions_taken else 1)
                else:
                    profit = 0.0
            else:
                profit = -bet
        
        self.results['true_counts'][int(true_count)] += 1
        self.results['bets'][bet] += 1
        
        return HandResult(
            player_cards=player_cards,
            dealer_cards=dealer_cards,
            action_taken=actions_taken,
            bet_amount=bet,
            profit=profit,
            true_count=true_count,
            is_blackjack=player_bj,
            is_double=(Action.DOUBLE in actions_taken)
        )
    
    def play_player_hand(self, cards: List[str], dealer_up: str, 
                        bet: float, actions: List[Action]) -> Optional[float]:
        """Play out the player's hand using strategy"""
        can_double = len(cards) == 2
        can_split = len(cards) == 2 and self.card_value(cards[0]) == self.card_value(cards[1])
        
        while True:
            total, is_soft = self.calculate_total(cards)
            
            if total >= 21:
                break
            
            if self.config.use_basic_strategy and self.counter:
                decision = self.counter.get_strategy_decision(
                    cards, dealer_up, can_double, can_split
                )
                action = decision.action
            else:
                action = random.choice([Action.HIT, Action.STAND])
            
            actions.append(action)
            
            if action == Action.HIT:
                cards.append(self.draw_card())
                can_double = False
                can_split = False
            elif action == Action.STAND:
                break
            elif action == Action.DOUBLE:
                cards.append(self.draw_card())
                return None
            elif action == Action.SPLIT:
                return self.handle_split(cards, dealer_up, bet)
            elif action == Action.SURRENDER:
                return -bet / 2
        
        return None
    
    def handle_split(self, cards: List[str], dealer_up: str, bet: float) -> float:
        """Handle split hands (simplified)"""
        total_profit = 0
        
        for card in cards[:2]:
            hand = [card, self.draw_card()]
            actions = []
            self.play_player_hand(hand, dealer_up, bet, actions)
            
            if self.calculate_total(hand)[0] <= 21:
                dealer_cards = [dealer_up, self.draw_card()]
                dealer_total = self.play_dealer_hand(dealer_cards)
                player_total = self.calculate_total(hand)[0]
                
                if dealer_total > 21 or player_total > dealer_total:
                    total_profit += bet
                elif player_total < dealer_total:
                    total_profit -= bet
        
        return total_profit
    
    def play_dealer_hand(self, cards: List[str]) -> int:
        """Play out dealer hand"""
        while True:
            total, is_soft = self.calculate_total(cards)
            
            if total > 21:
                return total
            elif total >= 17:
                if total == 17 and is_soft and self.config.dealer_hits_soft_17:
                    cards.append(self.draw_card())
                else:
                    return total
            else:
                cards.append(self.draw_card())
    
    def card_value(self, card: str) -> int:
        """Get card value for comparison"""
        if card == 'A':
            return 1
        elif card in ['J', 'Q', 'K']:
            return 10
        return int(card)
    
    def run_simulation(self, num_hands: Optional[int] = None) -> SimulationResults:
        """Run a complete simulation"""
        num_hands = num_hands or self.config.num_hands
        self.reset_simulation()
        
        bankroll = self.config.initial_bankroll
        hands_played = 0
        wins = losses = pushes = 0
        total_bet = 0
        profits = []
        max_bankroll = bankroll
        max_drawdown = 0
        
        print(f"Running {num_hands:,} hand simulation...")
        
        for i in range(num_hands):
            if i % 1000 == 0 and i > 0:
                print(f"  Completed {i:,} hands...")
            
            if bankroll <= 0:
                print(f"  Risk of ruin at hand {i}")
                break
            
            bet = min(self.calculate_bet(), bankroll)
            total_bet += bet
            
            result = self.play_hand(bet)
            self.results['hands'].append(result)
            
            bankroll += result.profit
            self.results['bankroll'].append(bankroll)
            profits.append(result.profit)
            
            if result.profit > 0:
                wins += 1
            elif result.profit < 0:
                losses += 1
            else:
                pushes += 1
            
            hands_played += 1
            
            max_bankroll = max(max_bankroll, bankroll)
            drawdown = (max_bankroll - bankroll) / max_bankroll
            max_drawdown = max(max_drawdown, drawdown)
        
        total_profit = bankroll - self.config.initial_bankroll
        win_rate = (wins / hands_played * 100) if hands_played > 0 else 0
        loss_rate = (losses / hands_played * 100) if hands_played > 0 else 0
        push_rate = (pushes / hands_played * 100) if hands_played > 0 else 0
        
        avg_bet = total_bet / hands_played if hands_played > 0 else 0
        house_edge = (-total_profit / total_bet * 100) if total_bet > 0 else 0
        player_advantage = -house_edge
        roi = (total_profit / self.config.initial_bankroll * 100)
        
        profits_array = np.array(profits)
        variance = float(np.var(profits_array))
        std_dev = float(np.std(profits_array))
        
        hourly_rate = (total_profit / hands_played * 60) if hands_played > 0 else 0
        
        if std_dev > 0:
            sharpe_ratio = float((np.mean(profits_array) / std_dev) * np.sqrt(60))
        else:
            sharpe_ratio = 0.0
        
        if len(profits) > 30:
            mean_profit = float(np.mean(profits_array))
            se = std_dev / np.sqrt(len(profits))
            ci_95 = (mean_profit - 1.96 * se, mean_profit + 1.96 * se)
        else:
            ci_95 = (0.0, 0.0)
        
        return SimulationResults(
            total_hands=hands_played,
            total_profit=round(total_profit, 2),
            final_bankroll=round(bankroll, 2),
            win_rate=round(win_rate, 2),
            loss_rate=round(loss_rate, 2),
            push_rate=round(push_rate, 2),
            house_edge=round(house_edge, 3),
            player_advantage=round(player_advantage, 3),
            average_bet=round(avg_bet, 2),
            roi=round(roi, 2),
            max_drawdown=round(max_drawdown * 100, 2),
            risk_of_ruin=(bankroll <= 0),
            hands_history=self.results['hands'][:100],
            bankroll_history=self.results['bankroll'],
            true_count_distribution=dict(self.results['true_counts']),
            bet_distribution=dict(self.results['bets']),
            hourly_rate=round(hourly_rate, 2),
            variance=round(variance, 2),
            standard_deviation=round(std_dev, 2),
            sharpe_ratio=round(sharpe_ratio, 3),
            confidence_interval_95=(round(ci_95[0], 3), round(ci_95[1], 3))
        )
    
    def run_multiple_simulations(self, num_sims: int = 100, 
                                hands_per_sim: int = 1000) -> Dict:
        """Run multiple simulations for statistical confidence"""
        print(f"Running {num_sims} simulations of {hands_per_sim:,} hands each...")
        
        all_results = []
        house_edges = []
        rois = []
        hourly_rates = []
        max_drawdowns = []
        ruin_count = 0
        
        for i in range(num_sims):
            if i % 10 == 0:
                print(f"  Simulation {i+1}/{num_sims}")
            
            result = self.run_simulation(hands_per_sim)
            all_results.append(result)
            house_edges.append(result.house_edge)
            rois.append(result.roi)
            hourly_rates.append(result.hourly_rate)
            max_drawdowns.append(result.max_drawdown)
            if result.risk_of_ruin:
                ruin_count += 1
        
        house_edges = np.array(house_edges)
        rois = np.array(rois)
        hourly_rates = np.array(hourly_rates)
        max_drawdowns = np.array(max_drawdowns)
        
        return {
            'num_simulations': num_sims,
            'hands_per_simulation': hands_per_sim,
            'total_hands': num_sims * hands_per_sim,
            'mean_house_edge': round(float(np.mean(house_edges)), 3),
            'std_house_edge': round(float(np.std(house_edges)), 3),
            'mean_roi': round(float(np.mean(rois)), 2),
            'std_roi': round(float(np.std(rois)), 2),
            'mean_hourly_rate': round(float(np.mean(hourly_rates)), 2),
            'mean_max_drawdown': round(float(np.mean(max_drawdowns)), 2),
            'risk_of_ruin_percentage': round(ruin_count / num_sims * 100, 2),
            'confidence_interval_95': (
                round(float(np.percentile(house_edges, 2.5)), 3),
                round(float(np.percentile(house_edges, 97.5)), 3)
            ),
            'roi_confidence_95': (
                round(float(np.percentile(rois, 2.5)), 2),
                round(float(np.percentile(rois, 97.5)), 2)
            )
        }
    
    def compare_strategies(self) -> Dict:
        """Compare different playing strategies"""
        print("\nComparing Strategies...")
        print("-" * 60)
        
        results = {}
        
        print("Testing random play...")
        self.config.use_basic_strategy = False
        self.config.use_counting = False
        results['random'] = self.run_simulation(10000)
        
        print("\nTesting basic strategy...")
        self.config.use_basic_strategy = True
        self.config.use_counting = False
        results['basic_strategy'] = self.run_simulation(10000)
        
        print("\nTesting basic strategy with counting...")
        self.config.use_basic_strategy = True
        self.config.use_counting = True
        self.config.use_deviations = False
        results['counting_no_deviations'] = self.run_simulation(10000)
        
        print("\nTesting full system...")
        self.config.use_basic_strategy = True
        self.config.use_counting = True
        self.config.use_deviations = True
        results['full_system'] = self.run_simulation(10000)
        
        return results

# ================================================================================
# INTERACTIVE MODE
# ================================================================================

class InteractiveMode:
    """Interactive card counting and strategy interface"""
    
    def __init__(self):
        self.assistant: Optional[CardCountingAssistant] = None
        self.running = True
        
    def clear_screen(self):
        """Clear the terminal screen"""
        os.system('cls' if os.name == 'nt' else 'clear')
    
    def display_header(self):
        """Display the application header"""
        print("=" * 70)
        print("COMPLETE BLACKJACK STRATEGY & COUNTING ASSISTANT".center(70))
        print("with Monte Carlo Validation & Kelly Criterion".center(70))
        print("=" * 70)
        print()
    
    def display_count_status(self):
        """Display current count status"""
        if not self.assistant:
            return
        
        true_count = self.assistant.get_true_count()
        advantage = self.assistant.get_player_advantage()
        bet_mult = self.assistant.get_bet_multiplier()
        
        print("\n" + "─" * 50)
        print(f"CURRENT STATUS ({self.assistant.system.value} System)")
        print("─" * 50)
        print(f"Running Count: {self.assistant.running_count:+d}")
        print(f"True Count: {true_count:+.1f}")
        print(f"Cards Seen: {self.assistant.cards_seen}")
        print(f"Decks Remaining: {self.assistant.get_decks_remaining():.1f}")
        print(f"Player Advantage: {advantage:+.2f}%")
        print(f"Bet Multiplier: {bet_mult}x")
        
        if self.assistant.should_take_insurance():
            print("Insurance: TAKE (Count high enough)")
        
        print("─" * 50)
    
    def run_monte_carlo(self):
        """Run Monte Carlo simulations"""
        self.clear_screen()
        self.display_header()
        
        print("MONTE CARLO SIMULATION")
        print("-" * 40)
        print("1. Quick Test (1,000 hands)")
        print("2. Standard Test (10,000 hands)")
        print("3. Full Validation (100,000 hands)")
        print("4. Strategy Comparison")
        print("5. Statistical Confidence (100 sims)")
        print("-" * 40)
        
        choice = input("Select option (1-5): ").strip()
        
        config = SimulationConfig(
            num_decks=self.assistant.num_decks if self.assistant else 6,
            counting_system=self.assistant.system if self.assistant else CountingSystem.HI_LO
        )
        
        simulator = MonteCarloSimulator(config)
        
        if choice == '1':
            result = simulator.run_simulation(1000)
            self._display_simulation_results(result)
        elif choice == '2':
            result = simulator.run_simulation(10000)
            self._display_simulation_results(result)
        elif choice == '3':
            result = simulator.run_simulation(100000)
            self._display_simulation_results(result)
        elif choice == '4':
            results = simulator.compare_strategies()
            self._display_strategy_comparison(results)
        elif choice == '5':
            results = simulator.run_multiple_simulations(100, 1000)
            self._display_confidence_results(results)
        
        input("\nPress Enter to continue...")
    
    def _display_simulation_results(self, result: SimulationResults):
        """Display simulation results"""
        print("\n" + "=" * 60)
        print("SIMULATION RESULTS")
        print("-" * 60)
        print(f"Hands Played: {result.total_hands:,}")
        print(f"Final Bankroll: ${result.final_bankroll:,.2f}")
        print(f"Total Profit: ${result.total_profit:,.2f}")
        print(f"Player Advantage: {result.player_advantage:.3f}%")
        print(f"ROI: {result.roi:.2f}%")
        print(f"Hourly Rate: ${result.hourly_rate:.2f}")
        print(f"Max Drawdown: {result.max_drawdown:.2f}%")
        print(f"Sharpe Ratio: {result.sharpe_ratio:.3f}")
        print(f"95% CI: ${result.confidence_interval_95[0]:.3f} to ${result.confidence_interval_95[1]:.3f}")
        print("=" * 60)
    
    def _display_strategy_comparison(self, results: Dict):
        """Display strategy comparison results"""
        print("\n" + "=" * 60)
        print("STRATEGY COMPARISON")
        print("-" * 60)
        
        for strategy, result in results.items():
            name = strategy.replace('_', ' ').title()
            print(f"\n{name}:")
            print(f"  Player Advantage: {result.player_advantage:.3f}%")
            print(f"  Win Rate: {result.win_rate:.2f}%")
            print(f"  ROI: {result.roi:.2f}%")
            print(f"  Hourly Rate: ${result.hourly_rate:.2f}")
        
        print("\n" + "-" * 60)
        print("ADVANTAGE ANALYSIS")
        
        if 'basic_strategy' in results and 'random' in results:
            improvement = results['random'].house_edge - results['basic_strategy'].house_edge
            print(f"Basic Strategy Advantage: {improvement:.3f}%")
        
        if 'full_system' in results and 'basic_strategy' in results:
            improvement = results['basic_strategy'].house_edge - results['full_system'].house_edge
            print(f"Card Counting Advantage: {improvement:.3f}%")
        
        print("=" * 60)
    
    def _display_confidence_results(self, results: Dict):
        """Display confidence interval results"""
        print("\n" + "=" * 60)
        print("STATISTICAL VALIDATION")
        print("-" * 60)
        print(f"Simulations: {results['num_simulations']}")
        print(f"Total Hands: {results['total_hands']:,}")
        print(f"Mean House Edge: {results['mean_house_edge']:.3f}%")
        print(f"95% CI: {results['confidence_interval_95'][0]:.3f}% to {results['confidence_interval_95'][1]:.3f}%")
        print(f"Risk of Ruin: {results['risk_of_ruin_percentage']:.2f}%")
        print("=" * 60)
    
    def kelly_betting_advisor(self):
        """Kelly Criterion betting advisor"""
        if not self.assistant:
            print("Error: No session started")
            return
        
        self.clear_screen()
        self.display_header()
        self.display_count_status()
        
        print("\nKELLY CRITERION BETTING ADVISOR")
        print("-" * 40)
        
        while True:
            try:
                bankroll_input = input("Enter your bankroll: $").strip()
                if bankroll_input.lower() == 'menu':
                    break
                
                bankroll = float(bankroll_input)
                
                kelly_info = self.assistant.get_kelly_bet(bankroll)
                
                print("\n" + "=" * 50)
                print("OPTIMAL BETTING RECOMMENDATION")
                print("-" * 50)
                print(f"Your Bankroll: ${bankroll:,.2f}")
                print(f"True Count: {kelly_info['true_count']:+.1f}")
                print(f"Player Advantage: {kelly_info['player_advantage']:+.2f}%")
                print(f"\nOptimal Bet: ${kelly_info['optimal_bet']:.0f}")
                print(f"Bet Spread: {kelly_info['spread_multiplier']}x")
                print(f"Kelly Fraction: {kelly_info['kelly_fraction']*100:.2f}% of bankroll")
                print(f"Risk of Ruin: {kelly_info['risk_of_ruin']:.2f}%")
                print(f"\nRecommended Bankroll: ${kelly_info['recommended_bankroll']:,.0f}")
                print("=" * 50)
                
                another = input("\nAnalyze another bankroll? (y/n): ").strip().lower()
                if another != 'y':
                    break
                    
            except ValueError:
                print("Invalid input. Please enter a number.")
    
    def main_menu(self):
        """Display main menu"""
        while self.running:
            self.clear_screen()
            self.display_header()
            
            if self.assistant:
                self.display_count_status()
            
            print("\nMAIN MENU")
            print("-" * 40)
            print("1. Start New Session")
            print("2. Input Cards" if self.assistant else "2. [Start session first]")
            print("3. Strategy Advisor" if self.assistant else "3. [Start session first]")
            print("4. Kelly Betting Advisor" if self.assistant else "4. [Start session first]")
            print("5. Monte Carlo Simulation")
            print("6. Practice Mode")
            print("7. View Strategy Tables")
            print("8. Show Statistics" if self.assistant else "8. [Start session first]")
            print("9. Quit")
            print("-" * 40)
            
            choice = input("\nSelect option (1-9): ").strip()
            
            if choice == '1':
                self.setup_game()
            elif choice == '2' and self.assistant:
                self.input_cards()
            elif choice == '3' and self.assistant:
                self.strategy_advisor()
            elif choice == '4' and self.assistant:
                self.kelly_betting_advisor()
            elif choice == '5':
                if not self.assistant:
                    self.setup_game()
                self.run_monte_carlo()
            elif choice == '9':
                self.running = False
            else:
                print("Feature not available or session not started")
                input("Press Enter to continue...")
    
    def setup_game(self):
        """Set up a new counting session"""
        self.clear_screen()
        self.display_header()
        
        print("SETUP NEW SESSION")
        print("-" * 40)
        
        while True:
            try:
                num_decks = input("Number of decks (1-8) [default: 6]: ").strip()
                if not num_decks:
                    num_decks = 6
                else:
                    num_decks = int(num_decks)
                
                if 1 <= num_decks <= 8:
                    break
                print("Please enter a number between 1 and 8")
            except ValueError:
                print("Invalid input. Please enter a number.")
        
        print("\nCounting Systems:")
        for i, system in enumerate(CountingSystem, 1):
            print(f"  {i}. {system.value}")
        
        while True:
            try:
                choice = input("Select system (1-4) [default: 1]: ").strip()
                if not choice:
                    system = CountingSystem.HI_LO
                    break
                
                choice = int(choice)
                if 1 <= choice <= 4:
                    system = list(CountingSystem)[choice - 1]
                    break
                print("Please enter a number between 1 and 4")
            except ValueError:
                print("Invalid input. Please enter a number.")
        
        surrender = input("\nIs surrender allowed? (y/n) [default: n]: ").strip().lower()
        surrender_allowed = (surrender == 'y')
        
        self.assistant = CardCountingAssistant(num_decks, system, surrender_allowed)
        print(f"\n✓ Session started with {num_decks} decks using {system.value} system")
        if surrender_allowed:
            print("✓ Surrender is allowed")
        input("\nPress Enter to continue...")
    
    def input_cards(self):
        """Input cards interface"""
        if not self.assistant:
            print("Error: No session started")
            return
            
        self.clear_screen()
        self.display_header()
        self.display_count_status()
        
        print("\nINPUT CARDS")
        print("-" * 40)
        print("Enter cards one at a time or multiple cards separated by spaces")
        print("Valid cards: 2-10, J, Q, K, A")
        print("Commands: 'reset', 'menu', 'quit'")
        print("-" * 40)
        
        while True:
            user_input = input("\nEnter card(s): ").strip().upper()
            
            if user_input == 'MENU':
                break
            elif user_input == 'RESET':
                if self.assistant:
                    self.assistant.reset()
                    print("✓ Count reset")
                    self.display_count_status()
            elif user_input == 'QUIT':
                self.running = False
                break
            elif user_input:
                if self.assistant:
                    cards = user_input.split()
                    for card in cards:
                        result = self.assistant.add_card(card)
                        if 'error' in result:
                            print(f"✗ {result['error']}")
                        else:
                            print(f"✓ {card} added (count value: {result['count_value']:+d})")
                    
                    self.display_count_status()
    
    def strategy_advisor(self):
        """Interactive strategy advisor for specific hands"""
        if not self.assistant:
            print("Error: No session started")
            return
        
        self.clear_screen()
        self.display_header()
        self.display_count_status()
        
        print("\nSTRATEGY ADVISOR")
        print("-" * 40)
        
        print("Mode Selection:")
        print("1. Live Game (cards will be counted)")
        print("2. Hypothetical (just advice, no counting)")
        mode_choice = input("\nSelect mode (1-2) [default: 1]: ").strip()
        is_live_game = (mode_choice != '2')
        
        if is_live_game:
            print("\n✓ LIVE GAME MODE - Cards will be added to the count")
        else:
            print("\n✓ HYPOTHETICAL MODE - Count won't change")
        
        print("-" * 40)
        print("Enter your hand and the dealer's up card for optimal play advice")
        print("Example: 'K 6' for your cards, '10' for dealer")
        print("Commands: 'menu', 'quit'")
        print("-" * 40)
        
        while True:
            player_input = input("\nYour cards (space-separated): ").strip().upper()
            if player_input == 'MENU':
                break
            elif player_input == 'QUIT':
                self.running = False
                break
            
            player_cards = player_input.split()
            if len(player_cards) < 2:
                print("Please enter at least 2 cards")
                continue
            
            dealer_input = input("Dealer's up card: ").strip().upper()
            if dealer_input == 'MENU':
                break
            elif dealer_input == 'QUIT':
                self.running = False
                break
            
            if is_live_game and self.assistant:
                print("\nAdding cards to count...")
                for card in player_cards:
                    result = self.assistant.add_card(card)
                    if 'error' not in result:
                        print(f"  {card}: {result['count_value']:+d}")
                
                result = self.assistant.add_card(dealer_input)
                if 'error' not in result:
                    print(f"  Dealer {dealer_input}: {result['count_value']:+d}")
                
                print(f"\nUpdated Running Count: {self.assistant.running_count:+d}")
                print(f"Updated True Count: {self.assistant.get_true_count():+.1f}")
            
            can_double = input("Can you double? (y/n) [default: y]: ").strip().lower() != 'n'
            can_split = input("Can you split? (y/n) [default: y]: ").strip().lower() != 'n'
            
            try:
                if self.assistant:
                    decision = self.assistant.get_strategy_decision(
                        player_cards, dealer_input, can_double, can_split
                    )
                    
                    self._display_strategy_decision(player_cards, dealer_input, decision)
                    
                    self.assistant.hand_history.append({
                        'player_cards': player_cards,
                        'dealer_card': dealer_input,
                        'decision': decision.action.value,
                        'true_count': self.assistant.get_true_count(),
                        'is_live': is_live_game,
                        'timestamp': datetime.now().isoformat()
                    })
                
            except Exception as e:
                print(f"Error analyzing hand: {e}")
    
    def _display_strategy_decision(self, player_cards: List[str], dealer_card: str, 
                                  decision: StrategyDecision):
        """Display a formatted strategy decision"""
        if not self.assistant:
            return
            
        print("\n" + "=" * 60)
        print("HAND ANALYSIS")
        print("-" * 60)
        
        player_total, is_soft, is_pair = self.assistant._analyze_hand(player_cards)
        hand_type = "Pair" if is_pair else "Soft" if is_soft else "Hard"
        print(f"Your Cards: {' '.join(player_cards)} ({hand_type} {player_total})")
        print(f"Dealer: {dealer_card}")
        print(f"True Count: {self.assistant.get_true_count():+.1f}")
        
        print(f"\n{'RECOMMENDATION:':<20} {self._action_to_string(decision.action)}")
        
        if decision.is_deviation:
            print("-" * 60)
            print(f"{'Basic Strategy:':<20} {self._action_to_string(decision.basic_action)}")
            print(f"{'Count Deviation:':<20} {self._action_to_string(decision.action)}")
            print(f"{'Deviation at TC:':<20} {decision.true_count_threshold:+.1f}")
        
        if decision.ev_difference:
            print(f"\n{'Expected Value Gain:':<20} {decision.ev_difference:.1%}")
            print(f"{'Per $100 Bet:':<20} ${decision.ev_difference * 100:.2f}")
        
        print(f"\n {decision.explanation}")
        
        print("=" * 60)
    
    def _action_to_string(self, action: Action) -> str:
        """Convert action enum to readable string"""
        action_map = {
            Action.HIT: "HIT",
            Action.STAND: "STAND",
            Action.DOUBLE: "DOUBLE DOWN",
            Action.SPLIT: "SPLIT",
            Action.SURRENDER: "SURRENDER",
            Action.INSURANCE: "TAKE INSURANCE"
        }
        return action_map.get(action, str(action.value))
    
    def run(self):
        """Run the interactive application"""
        try:
            self.main_menu()
        except KeyboardInterrupt:
            print("\n\nExiting...")
        finally:
            if self.assistant is not None and self.assistant.cards_seen > 0:
                print("\n" + "=" * 40)
                print("Thanks for using Blackjack Assistant!")
                print(f"Final Count: {self.assistant.running_count:+d}")
                print("=" * 40)

def main():
    """Main entry point"""
    app = InteractiveMode()
    app.run()

if __name__ == "__main__":
    main()
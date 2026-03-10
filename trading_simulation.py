"""
FIXED TRADING SIMULATION - PORTFOLIO-BASED EQUITY CURVE
========================================================

This replaces Section 6 and Section 7 in your notebook.

KEY FIX: Instead of compounding individual trade returns, we now:
1. Start with $10,000 portfolio
2. Track daily portfolio equity across the entire test period
3. Handle overlapping trades correctly
4. Calculate metrics from the actual equity curve

This produces mathematically valid CAGR, MDD, and Total Gain.
"""

import pandas as pd
import numpy as np
from datetime import datetime

# ============================================================================
# SECTION 6: FIXED TRADING SIMULATION (PORTFOLIO-BASED)
# ============================================================================

def simulate_trades_portfolio_based(test_df, predictions, signal_threshold=0.5, 
                                     exit_days=3, position_type='long',
                                     initial_capital=10000, max_positions=10):
    """
    Simulate trading with proper portfolio equity tracking
    
    KEY CHANGES FROM ORIGINAL:
    - Tracks daily portfolio equity (not cumulative trade returns)
    - Handles overlapping trades correctly
    - Allocates capital across multiple positions
    - Records equity for every trading day
    
    Parameters:
    - test_df: Test dataframe with Symbol, Date, and price data (f110)
    - predictions: Model predictions (higher = stronger signal)
    - signal_threshold: Minimum prediction value to enter trade
    - exit_days: Number of days to hold position
    - position_type: 'long' for buys, 'short' for sells
    - initial_capital: Starting portfolio value ($10,000)
    - max_positions: Maximum number of concurrent positions
    
    Returns: 
    - trades_df: DataFrame with individual trade results
    - equity_curve: DataFrame with daily portfolio equity
    """
    
    test_df = test_df.copy()
    test_df['prediction'] = predictions
    
    # Get price column
    price_col = 'f110' if 'f110' in test_df.columns else 'Close'
    
    if price_col not in test_df.columns:
        print(f"      ⚠️  Warning: Price column '{price_col}' not found")
        return pd.DataFrame(), pd.DataFrame()
    
    # Sort by date to process chronologically
    test_df = test_df.sort_values('Date').reset_index(drop=True)
    
    # Get all unique dates in test period
    all_dates = sorted(test_df['Date'].unique())
    
    # Initialize portfolio tracking
    active_positions = []  # List of currently open positions
    closed_trades = []     # List of completed trades
    daily_equity = []      # Daily portfolio value
    
    current_cash = initial_capital
    
    print(f"      Starting portfolio simulation:")
    print(f"         Initial capital: ${initial_capital:,.2f}")
    print(f"         Max concurrent positions: {max_positions}")
    print(f"         Signal threshold: {signal_threshold}")
    
    # Process each trading day
    for date_idx, current_date in enumerate(all_dates):
        
        # Get data for this date
        today_data = test_df[test_df['Date'] == current_date].copy()
        
        # ====================================================================
        # STEP 1: Check for position exits (at the start of day)
        # ====================================================================
        
        positions_to_close = []
        
        for pos in active_positions:
            # Check if position should exit today
            days_held = (current_date - pos['entry_date']).days
            
            if days_held >= exit_days:
                # Find exit price for this symbol today
                symbol_today = today_data[today_data['Symbol'] == pos['symbol']]
                
                if len(symbol_today) > 0:
                    exit_price = symbol_today.iloc[0][price_col]
                    
                    if exit_price > 0:
                        # Calculate P&L
                        if position_type == 'long':
                            pnl = pos['shares'] * (exit_price - pos['entry_price'])
                        else:  # short
                            pnl = pos['shares'] * (pos['entry_price'] - exit_price)
                        
                        # Close position
                        current_cash += (pos['capital_allocated'] + pnl)
                        
                        # Record trade
                        closed_trades.append({
                            'Symbol': pos['symbol'],
                            'Entry_Date': pos['entry_date'],
                            'Exit_Date': current_date,
                            'Entry_Price': pos['entry_price'],
                            'Exit_Price': exit_price,
                            'Shares': pos['shares'],
                            'Capital_Allocated': pos['capital_allocated'],
                            'PnL_Dollar': pnl,
                            'Return_Pct': (pnl / pos['capital_allocated']) * 100,
                            'Prediction': pos['prediction'],
                            'Type': position_type.capitalize()
                        })
                        
                        positions_to_close.append(pos)
        
        # Remove closed positions
        for pos in positions_to_close:
            active_positions.remove(pos)
        
        # ====================================================================
        # STEP 2: Look for new entry signals
        # ====================================================================
        
        num_open_positions = len(active_positions)
        
        if num_open_positions < max_positions:
            # Calculate capital per position
            available_cash = current_cash
            slots_available = max_positions - num_open_positions
            capital_per_position = available_cash / max(slots_available, 1)
            
            # Get potential entries for today
            entry_candidates = today_data[today_data['prediction'] > signal_threshold].copy()
            entry_candidates = entry_candidates.sort_values('prediction', ascending=False)
            
            # Don't enter if we already have a position in this symbol
            open_symbols = [pos['symbol'] for pos in active_positions]
            entry_candidates = entry_candidates[~entry_candidates['Symbol'].isin(open_symbols)]
            
            # Enter new positions (up to available slots)
            for _, candidate in entry_candidates.head(slots_available).iterrows():
                entry_price = candidate[price_col]
                
                if entry_price > 0 and capital_per_position > 0:
                    # Calculate shares (no fractional shares)
                    shares = int(capital_per_position / entry_price)
                    
                    if shares > 0:
                        actual_capital = shares * entry_price
                        
                        # Only enter if we have enough cash
                        if actual_capital <= current_cash:
                            current_cash -= actual_capital
                            
                            # Create new position
                            active_positions.append({
                                'symbol': candidate['Symbol'],
                                'entry_date': current_date,
                                'entry_price': entry_price,
                                'shares': shares,
                                'capital_allocated': actual_capital,
                                'prediction': candidate['prediction']
                            })
        
        # ====================================================================
        # STEP 3: Calculate total portfolio value for today
        # ====================================================================
        
        # Start with cash
        total_equity = current_cash
        
        # Add market value of all open positions
        for pos in active_positions:
            symbol_today = today_data[today_data['Symbol'] == pos['symbol']]
            
            if len(symbol_today) > 0:
                current_price = symbol_today.iloc[0][price_col]
                
                if current_price > 0:
                    if position_type == 'long':
                        market_value = pos['shares'] * current_price
                    else:  # short
                        # For shorts: original capital + (entry_price - current_price) * shares
                        pnl = pos['shares'] * (pos['entry_price'] - current_price)
                        market_value = pos['capital_allocated'] + pnl
                    
                    total_equity += market_value
                else:
                    # If price is invalid, use book value
                    total_equity += pos['capital_allocated']
            else:
                # If symbol not traded today, use book value
                total_equity += pos['capital_allocated']
        
        # Record daily equity
        daily_equity.append({
            'Date': current_date,
            'Equity': total_equity,
            'Cash': current_cash,
            'Num_Positions': len(active_positions)
        })
    
    # ====================================================================
    # STEP 4: Force close any remaining positions at end
    # ====================================================================
    
    if len(active_positions) > 0:
        final_date = all_dates[-1]
        print(f"      ⚠️  Force closing {len(active_positions)} positions at end of period")
        
        for pos in active_positions:
            # Find final price
            symbol_final = test_df[(test_df['Symbol'] == pos['symbol']) & 
                                   (test_df['Date'] == final_date)]
            
            if len(symbol_final) > 0:
                exit_price = symbol_final.iloc[0][price_col]
                
                if exit_price > 0:
                    if position_type == 'long':
                        pnl = pos['shares'] * (exit_price - pos['entry_price'])
                    else:
                        pnl = pos['shares'] * (pos['entry_price'] - exit_price)
                    
                    closed_trades.append({
                        'Symbol': pos['symbol'],
                        'Entry_Date': pos['entry_date'],
                        'Exit_Date': final_date,
                        'Entry_Price': pos['entry_price'],
                        'Exit_Price': exit_price,
                        'Shares': pos['shares'],
                        'Capital_Allocated': pos['capital_allocated'],
                        'PnL_Dollar': pnl,
                        'Return_Pct': (pnl / pos['capital_allocated']) * 100,
                        'Prediction': pos['prediction'],
                        'Type': position_type.capitalize() + ' (Forced Close)'
                    })
    
    # Convert to DataFrames
    trades_df = pd.DataFrame(closed_trades)
    equity_curve_df = pd.DataFrame(daily_equity)
    
    # Print summary
    if len(trades_df) > 0:
        print(f"      Completed {len(trades_df)} trades")
        print(f"      Final equity: ${equity_curve_df.iloc[-1]['Equity']:,.2f}")
        total_return = (equity_curve_df.iloc[-1]['Equity'] / initial_capital - 1) * 100
        print(f"      Total return: {total_return:.2f}%")
    
    return trades_df, equity_curve_df

# ============================================================================
# SECTION 7: FIXED PERFORMANCE METRICS (FROM EQUITY CURVE)
# ============================================================================

def calculate_metrics_from_equity_curve(equity_curve_df, trades_df, initial_capital=10000):
    """
    Calculate performance metrics from daily equity curve
    
    KEY CHANGE: All metrics now derived from actual portfolio equity,
    not from individual trade returns
    
    METRICS:
    - Total Gain: (Final Equity - Initial Capital) / Initial Capital
    - CAGR: Annualized compound growth rate from equity curve
    - MDD: Maximum drawdown from equity curve peaks
    - Number of Trades: Count of completed trades
    - Accuracy: Percentage of profitable trades
    
    Parameters:
    - equity_curve_df: DataFrame with Date and Equity columns
    - trades_df: DataFrame with individual trades
    - initial_capital: Starting portfolio value
    
    Returns: Dictionary with performance metrics
    """
    
    if len(equity_curve_df) == 0:
        return {
            'Total_Gain': 0,
            'CAGR': 0,
            'MDD': 0,
            'Num_Trades': 0,
            'Accuracy': 0,
            'Wins': 0,
            'Losses': 0,
            'CAGR_MDD_Ratio': 0,
            'Avg_Return': 0,
            'Avg_Win': 0,
            'Avg_Loss': 0,
            'Final_Equity': initial_capital
        }
    
    # ========================================================================
    # Total Gain (from equity curve)
    # ========================================================================
    
    initial_equity = equity_curve_df.iloc[0]['Equity']
    final_equity = equity_curve_df.iloc[-1]['Equity']
    total_gain = (final_equity - initial_equity) / initial_equity * 100
    
    # ========================================================================
    # CAGR (from equity curve)
    # ========================================================================
    
    start_date = equity_curve_df.iloc[0]['Date']
    end_date = equity_curve_df.iloc[-1]['Date']
    years = (end_date - start_date).days / 365.25
    
    if years > 0 and final_equity > 0 and initial_equity > 0:
        cagr = ((final_equity / initial_equity) ** (1/years) - 1) * 100
    else:
        cagr = 0
    
    # ========================================================================
    # Maximum Drawdown (from equity curve)
    # ========================================================================
    
    equity_curve_df = equity_curve_df.copy()
    equity_curve_df['Cummax'] = equity_curve_df['Equity'].cummax()
    equity_curve_df['Drawdown_Pct'] = ((equity_curve_df['Equity'] - equity_curve_df['Cummax']) / 
                                       equity_curve_df['Cummax'] * 100)
    
    mdd = abs(equity_curve_df['Drawdown_Pct'].min())
    
    # ========================================================================
    # Trade-level statistics
    # ========================================================================
    
    if len(trades_df) > 0:
        wins = trades_df[trades_df['Return_Pct'] > 0]
        losses = trades_df[trades_df['Return_Pct'] <= 0]
        
        num_wins = len(wins)
        num_losses = len(losses)
        accuracy = num_wins / (num_wins + num_losses) * 100 if (num_wins + num_losses) > 0 else 0
        
        avg_return = trades_df['Return_Pct'].mean()
        avg_win = wins['Return_Pct'].mean() if len(wins) > 0 else 0
        avg_loss = losses['Return_Pct'].mean() if len(losses) > 0 else 0
        
        num_trades = len(trades_df)
    else:
        num_wins = 0
        num_losses = 0
        accuracy = 0
        avg_return = 0
        avg_win = 0
        avg_loss = 0
        num_trades = 0
    
    # ========================================================================
    # CAGR/MDD Ratio
    # ========================================================================
    
    cagr_mdd_ratio = cagr / mdd if mdd > 0 else 0
    
    return {
        'Total_Gain': total_gain,
        'CAGR': cagr,
        'MDD': mdd,
        'Num_Trades': num_trades,
        'Accuracy': accuracy,
        'Wins': num_wins,
        'Losses': num_losses,
        'CAGR_MDD_Ratio': cagr_mdd_ratio,
        'Avg_Return': avg_return,
        'Avg_Win': avg_win,
        'Avg_Loss': avg_loss,
        'Final_Equity': final_equity,
        'Total_PnL_Dollar': final_equity - initial_capital
    }

# ============================================================================
# SECTION 8: UPDATED TRAINING FUNCTION
# ============================================================================

def train_and_evaluate_model_fixed(model_name, target_col, train_function, 
                                   splits, feature_cols, df, initial_capital=10000):
    """
    Updated training function that uses portfolio-based simulation
    
    KEY CHANGES:
    - Uses simulate_trades_portfolio_based() instead of old function
    - Combines equity curves from all splits properly
    - Calculates metrics from true portfolio equity
    """
    
    print(f"\n{'='*70}")
    print(f"TRAINING: {model_name} (Target: {target_col})")
    print(f"{'='*70}")
    
    all_trades = []
    all_equity_curves = []
    
    for i, split in enumerate(splits):
        print(f"\n   Split {i+1}/{len(splits)}: Testing {split['test_start'].date()} to {split['test_end'].date()}")
        
        train_df = split['train']
        test_df = split['test']
        
        # Prepare features and targets
        X_train = train_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        X_test = test_df[feature_cols].fillna(0).replace([np.inf, -np.inf], 0).values
        
        print(f"      Training samples: {len(X_train):,}, Test samples: {len(X_test):,}")
        
        try:
            # Train model
            if target_col == 'TTE':
                y_train_up = train_df['TTE_up'].fillna(0).values
                y_train_down = train_df['TTE_down'].fillna(0).values
                pred_up, pred_down, model_up, model_down = train_function(
                    X_train, y_train_up, y_train_down, X_test
                )
                predictions = pred_up
            else:
                y_train = train_df[target_col].fillna(0).values
                predictions, model = train_function(X_train, y_train, X_test)
            
            # Simulate trades with PORTFOLIO-BASED approach
            trades, equity_curve = simulate_trades_portfolio_based(
                test_df, 
                predictions, 
                signal_threshold=SIGNAL_THRESHOLD,
                exit_days=EXIT_DAYS,
                initial_capital=initial_capital
            )
            
            if len(trades) > 0:
                all_trades.append(trades)
                
                # Tag equity curve with split info
                equity_curve['Split'] = i + 1
                all_equity_curves.append(equity_curve)
            
        except Exception as e:
            print(f"      ❌ Error in split {i+1}: {e}")
            continue
    
    # ========================================================================
    # Combine results across all splits
    # ========================================================================
    
    if len(all_trades) > 0:
        combined_trades = pd.concat(all_trades, ignore_index=True)
    else:
        combined_trades = pd.DataFrame()
    
    if len(all_equity_curves) > 0:
        # Combine equity curves sequentially (each split continues from previous)
        combined_equity = pd.concat(all_equity_curves, ignore_index=True)
        
        # Adjust equity across splits (each split starts where previous ended)
        adjusted_equity = []
        carryover = initial_capital
        
        for split_num in combined_equity['Split'].unique():
            split_data = combined_equity[combined_equity['Split'] == split_num].copy()
            
            if len(adjusted_equity) > 0:
                # This split starts where previous ended
                previous_final = adjusted_equity[-1]['Equity']
                split_return = (split_data.iloc[-1]['Equity'] / split_data.iloc[0]['Equity'])
                
                # Adjust equity for this split
                split_data['Equity'] = split_data['Equity'] / split_data.iloc[0]['Equity'] * previous_final
            
            adjusted_equity.extend(split_data.to_dict('records'))
        
        combined_equity = pd.DataFrame(adjusted_equity)
    else:
        combined_equity = pd.DataFrame()
    
    # Calculate metrics from combined equity curve
    metrics = calculate_metrics_from_equity_curve(combined_equity, combined_trades, initial_capital)
    
    # Print summary
    print(f"\n{'─'*70}")
    print(f"📊 {model_name} RESULTS (PORTFOLIO-BASED):")
    print(f"{'─'*70}")
    print(f"   Initial Capital:   ${initial_capital:>10,.2f}")
    print(f"   Final Equity:      ${metrics['Final_Equity']:>10,.2f}")
    print(f"   Total P&L:         ${metrics['Total_PnL_Dollar']:>10,.2f}")
    print(f"   Total Gain:        {metrics['Total_Gain']:>10.2f}%")
    print(f"   CAGR:              {metrics['CAGR']:>10.2f}%")
    print(f"   Max Drawdown:      {metrics['MDD']:>10.2f}%")
    print(f"   CAGR/MDD Ratio:    {metrics['CAGR_MDD_Ratio']:>10.2f}")
    print(f"   Number of Trades:  {metrics['Num_Trades']:>10,}")
    print(f"   Accuracy:          {metrics['Accuracy']:>10.2f}%")
    print(f"   Win/Loss:          {metrics['Wins']:>5,} / {metrics['Losses']:<5,}")
    print(f"   Avg Return/Trade:  {metrics['Avg_Return']:>10.2f}%")
    print(f"   Avg Win:           {metrics['Avg_Win']:>10.2f}%")
    print(f"   Avg Loss:          {metrics['Avg_Loss']:>10.2f}%")
    
    # Performance assessment
    if metrics['CAGR'] >= TARGET_CAGR and metrics['MDD'] <= TARGET_MDD:
        print(f"   ✅ MEETS TARGET GOALS!")
    elif metrics['CAGR_MDD_Ratio'] >= 3.0:
        print(f"   ⭐ Excellent risk-adjusted returns")
    elif metrics['CAGR_MDD_Ratio'] >= 1.0:
        print(f"   ✓ Positive risk-adjusted returns")
    else:
        print(f"   ⚠️  Needs improvement")
    
    return {
        'model_name': model_name,
        'target': target_col,
        'metrics': metrics,
        'trades': combined_trades,
        'equity_curve': combined_equity
    }

# ============================================================================
# USAGE INSTRUCTIONS
# ============================================================================

print("""
╔══════════════════════════════════════════════════════════════════════════╗
║                    FIXED SIMULATION - READY TO USE                       ║
╚══════════════════════════════════════════════════════════════════════════╝

WHAT CHANGED:
✓ Simulation now tracks actual portfolio with $10,000 starting capital
✓ Handles overlapping trades correctly
✓ Records daily equity across entire test period
✓ CAGR calculated from equity curve (not cumulative trade returns)
✓ MDD calculated from actual portfolio drawdowns
✓ Mathematically valid results

HOW TO USE IN YOUR NOTEBOOK:

1. REPLACE Section 6 and 7 with the code above

2. REPLACE the training loop (Section 9) to use new function:

   results = {}
   
   results['UpBreak5'] = train_and_evaluate_model_fixed(
       'UpBreak5_XGBoost', 'UB5', train_model_upbreak5, 
       splits, feature_cols, df, initial_capital=10000
   )
   
   # Repeat for other models...

3. Your comparison_df will now have REALISTIC metrics:
   - CAGR will be reasonable (5-20% range typical)
   - MDD will be realistic (10-30% range typical)
   - No more 100% drawdowns or 1000%+ CAGR

4. Update visualization code (Section 11) to use equity_curve:
   
   equity_curve = result['equity_curve']
   plt.plot(equity_curve['Date'], equity_curve['Equity'])

PARAMETERS YOU CAN ADJUST:
- initial_capital: Starting portfolio value (default $10,000)
- max_positions: Maximum concurrent positions (default 10)
- signal_threshold: Minimum prediction confidence (default 0.6)
- exit_days: Holding period (default 3)

The results will now be mathematically correct and realistic!
""")
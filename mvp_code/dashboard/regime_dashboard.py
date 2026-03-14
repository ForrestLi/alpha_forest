"""
HTML Dashboard Generator for Alpha Forest MVP
Generates interactive HTML reports for backtest results
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime


class RegimeDashboard:
    """Generate HTML dashboard for regime detection backtest"""
    
    def __init__(self, title: str = "Alpha Forest - Regime Dashboard"):
        self.title = title
        self.sections = []
        
    def add_header(self):
        """Add dashboard header"""
        self.sections.append(f"""
        <div class="header">
            <h1>{self.title}</h1>
            <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        """)
        
    def add_summary_cards(self, summary: Dict[str, Any]):
        """Add summary statistic cards"""
        cards = f"""
        <div class="summary-cards">
            <div class="card">
                <h3>Total Weeks</h3>
                <p class="big-number">{summary.get('total_weeks', 'N/A')}</p>
            </div>
            <div class="card">
                <h3>Total Folds</h3>
                <p class="big-number">{summary.get('total_folds', 'N/A')}</p>
            </div>
            <div class="card">
                <h3>Avg Position</h3>
                <p class="big-number">{summary.get('avg_position_adjustment', 0):.1%}</p>
            </div>
            <div class="card">
                <h3>Position Std</h3>
                <p class="big-number">{summary.get('position_adjustment_std', 0):.1%}</p>
            </div>
        </div>
        """
        self.sections.append(cards)
        
    def add_regime_distribution(self, summary: Dict[str, Any]):
        """Add regime distribution chart"""
        regime_dist = summary.get('regime_distribution', {})
        total = sum(regime_dist.values())
        
        colors = {'Bull': '#22c55e', 'Bear': '#ef4444', 'HighVol': '#f59e0b'}
        
        bars = ""
        for state in ['Bull', 'Bear', 'HighVol']:
            count = regime_dist.get(state, 0)
            pct = count / total * 100 if total > 0 else 0
            color = colors.get(state, '#6b7280')
            bars += f"""
            <div class="regime-bar">
                <span class="regime-label">{state}</span>
                <div class="bar-container">
                    <div class="bar" style="width: {pct}%; background-color: {color};"></div>
                </div>
                <span class="regime-value">{count} ({pct:.1f}%)</span>
            </div>
            """
            
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Regime Distribution</h2>
            <div class="regime-chart">{bars}</div>
        </div>
        """)
        
    def add_regime_by_position(self, summary: Dict[str, Any]):
        """Add regime position sizing chart"""
        rows = ""
        for state in ['Bull', 'Bear', 'HighVol']:
            weeks = summary.get(f'{state}_weeks', 0)
            avg_adj = summary.get(f'{state}_avg_adjustment', 0)
            if weeks > 0:
                rows += f"""
                <tr>
                    <td>{state}</td>
                    <td>{weeks}</td>
                    <td>{avg_adj:.1%}</td>
                </tr>
                """
                
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Position Sizing by Regime</h2>
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Regime</th>
                        <th>Weeks</th>
                        <th>Avg Adjustment</th>
                    </tr>
                </thead>
                <tbody>
                    {rows}
                </tbody>
            </table>
        </div>
        """)
        
    def add_timeline_chart(self, timeline: pd.DataFrame):
        """Add regime timeline visualization"""
        if timeline.empty:
            return
            
        # Create simple HTML chart using table
        timeline_html = timeline.tail(30).to_html(
            classes='timeline-table',
            index=False,
            border=0
        )
        
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Recent Regime Timeline (Last 30 Weeks)</h2>
            <div class="table-container">
                {timeline_html}
            </div>
        </div>
        """)
        
    def add_current_signal(self, timeline: pd.DataFrame):
        """Add current trading signal"""
        if timeline.empty:
            return
            
        last = timeline.iloc[-1]
        
        self.sections.append(f"""
        <div class="signal-box">
            <h2>Current Trading Signal</h2>
            <div class="signal-content">
                <div class="signal-state" style="color: {'#22c55e' if last['dominant'] == 'Bull' else '#ef4444' if last['dominant'] == 'Bear' else '#f59e0b'}">
                    {last['dominant']}
                </div>
                <div class="signal-details">
                    <p><strong>Position Adjustment:</strong> {last['position_adj']:.1%}</p>
                    <p><strong>Confidence:</strong></p>
                    <ul>
                        <li>Bull: {last['Bull']:.1%}</li>
                        <li>Bear: {last['Bear']:.1%}</li>
                        <li>HighVol: {last['HighVol']:.1%}</li>
                    </ul>
                </div>
            </div>
        </div>
        """)
        
    def generate_html(self) -> str:
        """Generate complete HTML dashboard"""
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%);
            min-height: 100vh;
            padding: 20px;
            color: #e2e8f0;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            text-align: center;
            padding: 30px;
            background: rgba(255,255,255,0.1);
            border-radius: 16px;
            margin-bottom: 30px;
            backdrop-filter: blur(10px);
        }}
        .header h1 {{
            font-size: 2.5rem;
            background: linear-gradient(90deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .timestamp {{
            color: #94a3b8;
            font-size: 0.9rem;
        }}
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .card {{
            background: rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .card h3 {{
            color: #94a3b8;
            font-size: 0.9rem;
            margin-bottom: 10px;
        }}
        .big-number {{
            font-size: 2rem;
            font-weight: bold;
            color: #60a5fa;
        }}
        .chart-section {{
            background: rgba(255,255,255,0.1);
            border-radius: 16px;
            padding: 25px;
            margin-bottom: 30px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .chart-section h2 {{
            color: #e2e8f0;
            margin-bottom: 20px;
            font-size: 1.3rem;
        }}
        .regime-chart {{
            display: flex;
            flex-direction: column;
            gap: 15px;
        }}
        .regime-bar {{
            display: flex;
            align-items: center;
            gap: 15px;
        }}
        .regime-label {{
            width: 80px;
            font-weight: 600;
        }}
        .bar-container {{
            flex: 1;
            height: 24px;
            background: rgba(255,255,255,0.1);
            border-radius: 12px;
            overflow: hidden;
        }}
        .bar {{
            height: 100%;
            border-radius: 12px;
            transition: width 0.5s ease;
        }}
        .regime-value {{
            width: 100px;
            text-align: right;
            color: #94a3b8;
        }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .data-table th, .data-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        .data-table th {{
            color: #94a3b8;
            font-weight: 600;
            font-size: 0.9rem;
        }}
        .data-table tr:hover {{
            background: rgba(255,255,255,0.05);
        }}
        .table-container {{
            overflow-x: auto;
        }}
        .timeline-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
        }}
        .timeline-table th, .timeline-table td {{
            padding: 8px;
            text-align: center;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }}
        .timeline-table th {{
            background: rgba(255,255,255,0.1);
            color: #94a3b8;
        }}
        .signal-box {{
            background: linear-gradient(135deg, rgba(96, 165, 250, 0.2), rgba(167, 139, 250, 0.2));
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 30px;
            border: 1px solid rgba(96, 165, 250, 0.3);
        }}
        .signal-box h2 {{
            margin-bottom: 20px;
        }}
        .signal-content {{
            display: flex;
            gap: 40px;
            align-items: center;
        }}
        .signal-state {{
            font-size: 3rem;
            font-weight: bold;
        }}
        .signal-details {{
            flex: 1;
        }}
        .signal-details p {{
            margin-bottom: 8px;
        }}
        .signal-details ul {{
            list-style: none;
            display: flex;
            gap: 20px;
        }}
        .signal-details li {{
            padding: 5px 12px;
            background: rgba(255,255,255,0.1);
            border-radius: 8px;
        }}
        @media (max-width: 768px) {{
            .signal-content {{
                flex-direction: column;
                gap: 20px;
            }}
            .header h1 {{
                font-size: 1.8rem;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        {''.join(self.sections)}
    </div>
</body>
</html>
"""
        return html
    
    def save(self, filepath: str):
        """Save dashboard to file"""
        html = self.generate_html()
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)
        print(f"Dashboard saved to: {filepath}")
        

def generate_dashboard(summary: Dict[str, Any], timeline: pd.DataFrame, 
                       output_path: str = "regime_dashboard.html"):
    """Generate and save dashboard"""
    dashboard = RegimeDashboard()
    dashboard.add_header()
    dashboard.add_summary_cards(summary)
    dashboard.add_regime_distribution(summary)
    dashboard.add_regime_by_position(summary)
    dashboard.add_timeline_chart(timeline)
    dashboard.add_current_signal(timeline)
    dashboard.save(output_path)
    return output_path


if __name__ == "__main__":
    # Test with sample data
    summary = {
        'total_weeks': 180,
        'total_folds': 45,
        'avg_position_adjustment': 0.689,
        'position_adjustment_std': 0.245,
        'regime_distribution': {'Bull': 89, 'Bear': 41, 'HighVol': 50},
        'Bull_weeks': 89, 'Bull_avg_adjustment': 0.912,
        'Bear_weeks': 41, 'Bear_avg_adjustment': 0.564,
        'HighVol_weeks': 50, 'HighVol_avg_adjustment': 0.395
    }
    
    timeline = pd.DataFrame({
        'week': range(170, 180),
        'Bull': np.random.rand(10),
        'Bear': np.random.rand(10),
        'HighVol': np.random.rand(10),
        'dominant': ['Bull']*7 + ['HighVol']*2 + ['Bear'],
        'position_adj': np.random.rand(10) * 0.5 + 0.3
    })
    # Normalize probabilities
    total = timeline['Bull'] + timeline['Bear'] + timeline['HighVol']
    timeline['Bull'] = timeline['Bull'] / total
    timeline['Bear'] = timeline['Bear'] / total
    timeline['HighVol'] = timeline['HighVol'] / total
    
    generate_dashboard(summary, timeline)

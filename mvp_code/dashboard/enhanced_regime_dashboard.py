"""
Enhanced HTML Dashboard Generator for Alpha Forest MVP
Generates interactive HTML reports with Chart.js visualizations
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime
import json


class EnhancedRegimeDashboard:
    """Generate enhanced HTML dashboard with interactive charts"""
    
    def __init__(self, title: str = "Alpha Forest - Regime Dashboard"):
        self.title = title
        self.sections = []
        self.chart_data = {}
        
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
        """Add regime distribution chart with Chart.js"""
        regime_dist = summary.get('regime_distribution', {})
        total = sum(regime_dist.values())
        
        # Prepare data for Chart.js
        labels = []
        data = []
        colors = []
        
        for state in ['Bull', 'Bear', 'HighVol']:
            count = regime_dist.get(state, 0)
            if count > 0:
                labels.append(state)
                data.append(count)
                colors.append({'Bull': '#22c55e', 'Bear': '#ef4444', 'HighVol': '#f59e0b'}[state])
        
        chart_id = 'regimeDistChart'
        self.chart_data[chart_id] = {
            'type': 'doughnut',
            'data': {
                'labels': labels,
                'datasets': [{
                    'data': data,
                    'backgroundColor': colors,
                    'borderWidth': 0
                }]
            },
            'options': {
                'responsive': True,
                'plugins': {
                    'legend': {'position': 'bottom', 'labels': {'color': '#e2e8f0'}}
                }
            }
        }
        
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Regime Distribution</h2>
            <div class="chart-container">
                <canvas id="{chart_id}"></canvas>
            </div>
        </div>
        """)
        
    def add_position_chart(self, summary: Dict[str, Any]):
        """Add position sizing by regime bar chart"""
        labels = []
        data = []
        colors = []
        
        for state in ['Bull', 'Bear', 'HighVol']:
            avg_adj = summary.get(f'{state}_avg_adjustment', 0)
            if summary.get(f'{state}_weeks', 0) > 0:
                labels.append(state)
                data.append(round(avg_adj * 100, 1))
                colors.append({'Bull': '#22c55e', 'Bear': '#ef4444', 'HighVol': '#f59e0b'}[state])
        
        chart_id = 'positionChart'
        self.chart_data[chart_id] = {
            'type': 'bar',
            'data': {
                'labels': labels,
                'datasets': [{
                    'label': 'Avg Position %',
                    'data': data,
                    'backgroundColor': colors,
                    'borderRadius': 8
                }]
            },
            'options': {
                'responsive': True,
                'plugins': {'legend': {'display': False}},
                'scales': {
                    'y': {
                        'beginAtZero': True,
                        'max': 100,
                        'ticks': {'color': '#94a3b8'},
                        'grid': {'color': 'rgba(255,255,255,0.1)'}
                    },
                    'x': {
                        'ticks': {'color': '#94a3b8'},
                        'grid': {'display': False}
                    }
                }
            }
        }
        
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Position Sizing by Regime</h2>
            <div class="chart-container">
                <canvas id="{chart_id}"></canvas>
            </div>
        </div>
        """)
        
    def add_regime_timeline_chart(self, timeline: pd.DataFrame):
        """Add regime timeline area chart"""
        if timeline.empty:
            return
        
        # Use last 40 weeks for readability
        df = timeline.tail(40).copy()
        
        chart_id = 'timelineChart'
        self.chart_data[chart_id] = {
            'type': 'line',
            'data': {
                'labels': df['week'].tolist(),
                'datasets': [
                    {
                        'label': 'Bull',
                        'data': df['Bull'].tolist(),
                        'borderColor': '#22c55e',
                        'backgroundColor': 'rgba(34, 197, 94, 0.2)',
                        'fill': True,
                        'tension': 0.4
                    },
                    {
                        'label': 'Bear',
                        'data': df['Bear'].tolist(),
                        'borderColor': '#ef4444',
                        'backgroundColor': 'rgba(239, 68, 68, 0.2)',
                        'fill': True,
                        'tension': 0.4
                    },
                    {
                        'label': 'HighVol',
                        'data': df['HighVol'].tolist(),
                        'borderColor': '#f59e0b',
                        'backgroundColor': 'rgba(245, 158, 11, 0.2)',
                        'fill': True,
                        'tension': 0.4
                    }
                ]
            },
            'options': {
                'responsive': True,
                'interaction': {'mode': 'index', 'intersect': False},
                'plugins': {
                    'legend': {'position': 'top', 'labels': {'color': '#e2e8f0'}}
                },
                'scales': {
                    'y': {
                        'beginAtZero': True,
                        'max': 1,
                        'ticks': {'color': '#94a3b8'},
                        'grid': {'color': 'rgba(255,255,255,0.1)'}
                    },
                    'x': {
                        'ticks': {'color': '#94a3b8'},
                        'grid': {'display': False}
                    }
                }
            }
        }
        
        self.sections.append(f"""
        <div class="chart-section">
            <h2>Regime Probability Timeline (Last 40 Weeks)</h2>
            <div class="chart-container-wide">
                <canvas id="{chart_id}"></canvas>
            </div>
        </div>
        """)
        
    def add_current_signal(self, timeline: pd.DataFrame):
        """Add current trading signal box"""
        if timeline.empty:
            return
            
        last = timeline.iloc[-1]
        
        colors = {'Bull': '#22c55e', 'Bear': '#ef4444', 'HighVol': '#f59e0b'}
        dominant_color = colors.get(last['dominant'], '#6b7280')
        
        self.sections.append(f"""
        <div class="signal-box" style="border-left: 4px solid {dominant_color};">
            <h2>Current Trading Signal</h2>
            <div class="signal-content">
                <div class="signal-state" style="color: {dominant_color}">
                    {last['dominant']}
                </div>
                <div class="signal-details">
                    <p><strong>Position Adjustment:</strong> {last['position_adj']:.1%}</p>
                    <div class="prob-bars">
                        <div class="prob-bar-item">
                            <span>Bull</span>
                            <div class="bar-track"><div class="bar-fill" style="width:{last['Bull']*100}%; background:#22c55e;"></div></div>
                            <span>{last['Bull']:.0%}</span>
                        </div>
                        <div class="prob-bar-item">
                            <span>Bear</span>
                            <div class="bar-track"><div class="bar-fill" style="width:{last['Bear']*100}%; background:#ef4444;"></div></div>
                            <span>{last['Bear']:.0%}</span>
                        </div>
                        <div class="prob-bar-item">
                            <span>HighVol</span>
                            <div class="bar-track"><div class="bar-fill" style="width:{last['HighVol']*100}%; background:#f59e0b;"></div></div>
                            <span>{last['HighVol']:.0%}</span>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """)
        
    def add_sotp_section(self, sotp_data: Dict[str, Any]):
        """Add SOTP valuation section"""
        if not sotp_data or 'error' in sotp_data:
            return
        
        val = sotp_data.get('valuation', {})
        
        # Rating color
        rating = val.get('rating', 'UNKNOWN')
        rating_color = {
            'UNDERVALUED': '#22c55e',
            'FAIR_VALUE': '#60a5fa',
            'OVERVALUED': '#ef4444'
        }.get(rating, '#6b7280')
        
        self.sections.append(f"""
        <div class="chart-section sotp-section">
            <h2>SOTP Valuation Analysis</h2>
            <div class="sotp-grid">
                <div class="sotp-card">
                    <h3>Current Price</h3>
                    <p class="sotp-value">${val.get('current_price', 0):.2f}</p>
                </div>
                <div class="sotp-card">
                    <h3>Intrinsic Value</h3>
                    <p class="sotp-value">${val.get('intrinsic_value', 0):.2f}</p>
                </div>
                <div class="sotp-card">
                    <h3>Discount</h3>
                    <p class="sotp-value" style="color: #22c55e;">{val.get('discount_pct', 0):.1f}%</p>
                </div>
                <div class="sotp-card">
                    <h3>Margin of Safety</h3>
                    <p class="sotp-value">{val.get('margin_of_safety', 0):.1%}</p>
                </div>
            </div>
            <div class="sotp-recommendation">
                <div class="rec-badge" style="background: {rating_color};">
                    {rating}
                </div>
                <div class="rec-details">
                    <p><strong>Score:</strong> {sotp_data.get('score', 0):.0f}/100</p>
                    <p><strong>Position:</strong> {sotp_data.get('position_pct', 'N/A')}</p>
                    <p><strong>Recommendation:</strong> {sotp_data.get('recommendation', 'N/A')}</p>
                </div>
            </div>
            <div class="sotp-fair">
                <p><strong>Regime-Adjusted Fair Value:</strong> <span class="fair-value">${val.get('regime_adj_fair_value', 0):.2f}</span></p>
            </div>
        </div>
        """)
        
    def generate_html(self) -> str:
        """Generate complete HTML dashboard with Chart.js"""
        
        # Serialize chart data
        chart_data_json = json.dumps(self.chart_data)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{self.title}</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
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
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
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
            font-size: 0.85rem;
            margin-bottom: 8px;
            font-weight: 500;
        }}
        .big-number {{
            font-size: 1.8rem;
            font-weight: bold;
            color: #60a5fa;
        }}
        .chart-section {{
            background: rgba(255,255,255,0.1);
            border-radius: 16px;
            padding: 25px;
            margin-bottom: 25px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .chart-section h2 {{
            color: #e2e8f0;
            margin-bottom: 20px;
            font-size: 1.2rem;
            font-weight: 600;
        }}
        .chart-container {{
            position: relative;
            height: 250px;
            width: 100%;
        }}
        .chart-container-wide {{
            position: relative;
            height: 300px;
            width: 100%;
        }}
        .signal-box {{
            background: linear-gradient(135deg, rgba(96, 165, 250, 0.15), rgba(167, 139, 250, 0.15));
            border-radius: 16px;
            padding: 25px;
            margin-bottom: 25px;
            border: 1px solid rgba(96, 165, 250, 0.3);
        }}
        .signal-box h2 {{
            margin-bottom: 20px;
            font-size: 1.2rem;
        }}
        .signal-content {{
            display: flex;
            gap: 30px;
            align-items: center;
            flex-wrap: wrap;
        }}
        .signal-state {{
            font-size: 2.5rem;
            font-weight: bold;
            min-width: 150px;
        }}
        .signal-details {{
            flex: 1;
            min-width: 200px;
        }}
        .signal-details p {{
            margin-bottom: 12px;
            font-size: 1rem;
        }}
        .prob-bars {{
            display: flex;
            flex-direction: column;
            gap: 8px;
        }}
        .prob-bar-item {{
            display: grid;
            grid-template-columns: 60px 1fr 50px;
            align-items: center;
            gap: 10px;
            font-size: 0.85rem;
        }}
        .bar-track {{
            height: 12px;
            background: rgba(255,255,255,0.1);
            border-radius: 6px;
            overflow: hidden;
        }}
        .bar-fill {{
            height: 100%;
            border-radius: 6px;
            transition: width 0.5s ease;
        }}
        .sotp-section {{
            background: linear-gradient(135deg, rgba(34, 197, 94, 0.1), rgba(96, 165, 250, 0.1));
        }}
        .sotp-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}
        .sotp-card {{
            background: rgba(255,255,255,0.08);
            border-radius: 12px;
            padding: 15px;
            text-align: center;
        }}
        .sotp-card h3 {{
            color: #94a3b8;
            font-size: 0.75rem;
            margin-bottom: 8px;
            font-weight: 500;
        }}
        .sotp-value {{
            font-size: 1.4rem;
            font-weight: bold;
            color: #e2e8f0;
        }}
        .sotp-recommendation {{
            display: flex;
            align-items: center;
            gap: 20px;
            padding: 15px;
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            margin-bottom: 15px;
        }}
        .rec-badge {{
            padding: 8px 20px;
            border-radius: 20px;
            font-weight: bold;
            font-size: 0.9rem;
        }}
        .rec-details p {{
            margin-bottom: 4px;
            font-size: 0.9rem;
        }}
        .sotp-fair {{
            padding: 12px;
            background: rgba(255,255,255,0.05);
            border-radius: 8px;
            text-align: center;
        }}
        .fair-value {{
            font-size: 1.3rem;
            font-weight: bold;
            color: #60a5fa;
        }}
        @media (max-width: 768px) {{
            .header h1 {{ font-size: 1.8rem; }}
            .signal-content {{ flex-direction: column; align-items: flex-start; }}
            .sotp-recommendation {{ flex-direction: column; align-items: flex-start; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        {''.join(self.sections)}
    </div>
    <script>
        const chartData = {chart_data_json};
        
        // Register Chart.js
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.borderColor = 'rgba(255,255,255,0.1)';
        
        // Create all charts
        Object.keys(chartData).forEach(chartId => {{
            const ctx = document.getElementById(chartId);
            if (ctx) {{
                new Chart(ctx, chartData[chartId]);
            }}
        }});
    </script>
</body>
</html>
"""
        return html
    
    def save(self, filepath: str):
        """Save dashboard to file"""
        html = self.generate_html()
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)
        print(f"Enhanced dashboard saved to: {filepath}")


def generate_enhanced_dashboard(
    summary: Dict[str, Any], 
    timeline: pd.DataFrame, 
    sotp_data: Optional[Dict[str, Any]] = None,
    output_path: str = "enhanced_dashboard.html"
):
    """Generate and save enhanced dashboard"""
    dashboard = EnhancedRegimeDashboard()
    dashboard.add_header()
    dashboard.add_summary_cards(summary)
    dashboard.add_regime_distribution(summary)
    dashboard.add_position_chart(summary)
    dashboard.add_regime_timeline_chart(timeline)
    dashboard.add_current_signal(timeline)
    if sotp_data:
        dashboard.add_sotp_section(sotp_data)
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
        'week': range(166, 206),
        'Bull': np.random.rand(40) * 0.5 + 0.3,
        'Bear': np.random.rand(40) * 0.3,
        'HighVol': np.random.rand(40) * 0.3,
    })
    total = timeline['Bull'] + timeline['Bear'] + timeline['HighVol']
    timeline['Bull'] = timeline['Bull'] / total
    timeline['Bear'] = timeline['Bear'] / total
    timeline['HighVol'] = timeline['HighVol'] / total
    timeline['dominant'] = timeline[['Bull', 'Bear', 'HighVol']].idxmax(axis=1)
    timeline['position_adj'] = np.random.rand(40) * 0.5 + 0.3
    
    sotp_data = {
        'score': 85,
        'position_pct': '65%',
        'recommendation': 'STRONG_BUY',
        'valuation': {
            'current_price': 154.45,
            'intrinsic_value': 911.35,
            'discount_pct': 490.1,
            'margin_of_safety': 0.40,
            'regime_adj_fair_value': 544.53,
            'rating': 'UNDERVALUED'
        }
    }
    
    generate_enhanced_dashboard(summary, timeline, sotp_data)

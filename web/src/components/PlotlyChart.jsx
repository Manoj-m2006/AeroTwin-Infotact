import React, { memo, useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

function PlotlyChart({ data, layout, height = 340 }) {
  const plotRef = useRef(null);

  useEffect(() => {
    const el = plotRef.current;
    if (!el || !data?.length) return;

    const baseGrid = 'rgba(148, 163, 184, 0.12)';
    const mergedLayout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {
        family: 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
        color: '#cbd5e1',
        size: 11.5,
      },
      hoverlabel: {
        bgcolor: '#0f172a',
        bordercolor: 'rgba(56, 189, 248, 0.4)',
        font: { color: '#f8fafc', size: 12 },
      },
      margin: { t: 28, r: 16, b: 42, l: 50 },
      legend: {
        orientation: 'h',
        yanchor: 'bottom',
        y: 1.02,
        xanchor: 'right',
        x: 1,
        font: { size: 11, color: '#94a3b8' },
      },
      ...layout,
      xaxis: {
        gridcolor: baseGrid,
        zerolinecolor: baseGrid,
        tickfont: { size: 11, color: '#94a3b8' },
        titlefont: { size: 11.5, color: '#94a3b8' },
        ...(layout?.xaxis || {}),
      },
      yaxis: {
        gridcolor: baseGrid,
        zerolinecolor: baseGrid,
        tickfont: { size: 11, color: '#94a3b8' },
        titlefont: { size: 11.5, color: '#94a3b8' },
        ...(layout?.yaxis || {}),
      },
    };

    Plotly.react(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: false,
    });
  }, [data, layout]);

  useEffect(() => {
    const el = plotRef.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  return <div ref={plotRef} style={{ width: '100%', height: `${height}px` }} />;
}

export default memo(PlotlyChart);

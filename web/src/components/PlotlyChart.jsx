import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

export default function PlotlyChart({ data, layout }) {
  const plotRef = useRef(null);

  useEffect(() => {
    const el = plotRef.current;
    if (!el || !data?.length) return undefined;

    Plotly.newPlot(
      el,
      data,
      {
        paper_bgcolor: '#111827',
        plot_bgcolor: '#0b1120',
        font: { color: '#f3f4f6', size: 12 },
        margin: { t: 36, r: 20, b: 44, l: 52 },
        ...layout,
      },
      { responsive: true, displayModeBar: false }
    );

    return () => {
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={plotRef} style={{ width: '100%', height: '380px' }} />;
}

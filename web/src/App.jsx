import React, { useEffect, useMemo, useState } from 'react';
import Blade3DViewer from './components/Blade3DViewer';
import PlotlyChart from './components/PlotlyChart';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

export default function App() {
  const [experiments, setExperiments] = useState([]);
  const [selectedExp, setSelectedExp] = useState('heat3d');
  const [timeVal, setTimeVal] = useState(20.0);
  const [fieldMode, setFieldMode] = useState('pinn');
  const [fieldData, setFieldData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API_BASE}/experiments`)
      .then((r) => r.json())
      .then((data) => setExperiments(data))
      .catch(() => setErrorMsg('Backend API unreachable. Start FastAPI on port 8000.'));

    fetch(`${API_BASE}/metrics`)
      .then((r) => r.json())
      .then((data) => setMetricsData(data))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const queryExp = selectedExp === 'inverse3d' ? 'heat3d' : selectedExp;
    const maxT = queryExp === 'heat1d' ? 1.0 : 20.0;
    const clampedT = Math.min(timeVal, maxT);

    setLoading(true);
    setErrorMsg('');
    fetch(`${API_BASE}/field/${queryExp}?time_s=${clampedT}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => {
        setFieldData(data);
        setLoading(false);
      })
      .catch((err) => {
        setErrorMsg(`Failed to load field data: ${err.message}`);
        setLoading(false);
      });
  }, [selectedExp, timeVal]);

  const activeValues = useMemo(() => {
    if (!fieldData) return [];
    if (fieldMode === 'reference') return fieldData.reference_values;
    if (fieldMode === 'error') return fieldData.abs_error;
    return fieldData.pinn_values;
  }, [fieldData, fieldMode]);

  const summaryStats = useMemo(() => {
    if (!activeValues.length) return null;
    const min = Math.min(...activeValues);
    const max = Math.max(...activeValues);
    const mean = activeValues.reduce((a, b) => a + b, 0) / activeValues.length;
    return { min, max, mean };
  }, [activeValues]);

  const plotConfig = useMemo(() => {
    if (!fieldData) return { data: [], layout: {} };

    if (fieldData.experiment_id === 'heat1d') {
      const xs = fieldData.coordinates.map((c) => c[0]);
      return {
        data: [
          { x: xs, y: fieldData.reference_values, name: 'FD Reference', mode: 'lines', line: { color: '#38bdf8', width: 3 } },
          { x: xs, y: fieldData.pinn_values, name: '1D PINN', mode: 'lines', line: { color: '#f59e0b', dash: 'dash', width: 2.5 } },
        ],
        layout: {
          title: `1D Profile at t* = ${fieldData.time_s.toFixed(2)}`,
          xaxis: { title: 'x*' },
          yaxis: { title: 'Dimensionless Temperature θ' },
        },
      };
    }

    if (fieldData.experiment_id === 'heat2d') {
      const xs = fieldData.coordinates.map((c) => c[0] * 1000);
      const ys = fieldData.coordinates.map((c) => c[1] * 1000);
      return {
        data: [
          {
            x: xs,
            y: ys,
            mode: 'markers',
            type: 'scatter',
            marker: {
              color: activeValues,
              colorscale: fieldMode === 'error' ? 'Viridis' : 'Hot',
              size: 5,
              colorbar: { title: fieldMode === 'error' ? '|ΔT| [°C]' : 'T [°C]' },
            },
          },
        ],
        layout: {
          title: `2D NACA 0012 (${fieldMode.toUpperCase()}) at t = ${fieldData.time_s.toFixed(1)} s`,
          xaxis: { title: 'x [mm]' },
          yaxis: { title: 'y [mm]', scaleanchor: 'x' },
        },
      };
    }

    // 3D spanwise temperature vs z scatter
    const zs = fieldData.coordinates.map((c) => c[2] * 1000);
    return {
      data: [
        {
          x: zs,
          y: fieldData.reference_values,
          name: '3D FEM Reference',
          mode: 'markers',
          marker: { color: '#38bdf8', size: 4, opacity: 0.55 },
        },
        {
          x: zs,
          y: fieldData.pinn_values,
          name: '3D PINN Prediction',
          mode: 'markers',
          marker: { color: '#f59e0b', size: 4, opacity: 0.6 },
        },
      ],
      layout: {
        title: `Spanwise Temperature Distribution at t = ${fieldData.time_s.toFixed(1)} s`,
        xaxis: { title: 'Span z [mm]' },
        yaxis: { title: 'Temperature [°C]' },
      },
    };
  }, [fieldData, activeValues, fieldMode]);

  const currentExpMetrics = metricsData?.[selectedExp];

  return (
    <div className="layout">
      <header className="header">
        <div>
          <h1>AeroTwin — Turbine Blade Thermal Digital Twin</h1>
          <div style={{ color: '#9ca3af', fontSize: '0.88rem', marginTop: 4 }}>
            Physics-Informed Neural Networks validated against independent FDM &amp; FEM solvers
          </div>
        </div>
        <span className="badge-sim">SIMULATED REFERENCE &amp; SYNTHETIC SENSORS (NOT ENGINE MEASUREMENTS)</span>
      </header>

      <section className="controls">
        <div className="control-group">
          <label htmlFor="exp-select">Experiment Stage</label>
          <select
            id="exp-select"
            value={selectedExp}
            onChange={(e) => {
              const val = e.target.value;
              setSelectedExp(val);
              setTimeVal(val === 'heat1d' ? 1.0 : 20.0);
            }}
          >
            {experiments.length ? (
              experiments.map((exp) => (
                <option key={exp.experiment_id} value={exp.experiment_id}>
                  [{exp.dimension}] {exp.title}
                </option>
              ))
            ) : (
              <option value="heat3d">[3D] 3D Twisted Blade Thermal PINN</option>
            )}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="mode-select">Visualization Field</label>
          <select id="mode-select" value={fieldMode} onChange={(e) => setFieldMode(e.target.value)}>
            <option value="pinn">PINN Prediction</option>
            <option value="reference">Numerical Reference (FD / FEM)</option>
            <option value="error">Pointwise Absolute Error |PINN - Ref|</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="time-slider">
            Time: {selectedExp === 'heat1d' ? `${Math.min(timeVal, 1.0).toFixed(2)} (t*)` : `${timeVal.toFixed(1)} s`}
          </label>
          <input
            id="time-slider"
            type="range"
            min={0}
            max={selectedExp === 'heat1d' ? 1.0 : 20.0}
            step={selectedExp === 'heat1d' ? 0.05 : 1.0}
            value={selectedExp === 'heat1d' ? Math.min(timeVal, 1.0) : timeVal}
            onChange={(e) => setTimeVal(parseFloat(e.target.value))}
          />
        </div>
      </section>

      {errorMsg && (
        <div className="card" style={{ borderColor: '#ef4444', marginBottom: 16, color: '#fca5a5' }}>
          {errorMsg}
        </div>
      )}

      {summaryStats && (
        <section className="metrics-grid">
          <div className="metric-box">
            <div className="label">Field Min ({fieldData?.unit})</div>
            <div className="value">{summaryStats.min.toFixed(2)}</div>
          </div>
          <div className="metric-box">
            <div className="label">Field Mean ({fieldData?.unit})</div>
            <div className="value">{summaryStats.mean.toFixed(2)}</div>
          </div>
          <div className="metric-box">
            <div className="label">Field Max ({fieldData?.unit})</div>
            <div className="value">{summaryStats.max.toFixed(2)}</div>
          </div>
          {selectedExp === 'inverse3d' && currentExpMetrics?.alpha_estimated_m2_s && (
            <>
              <div className="metric-box">
                <div className="label">
                  Inverse α (True: {(currentExpMetrics.alpha_true_m2_s * 1e6).toFixed(3)} mm²/s)
                </div>
                <div className="value">{(currentExpMetrics.alpha_estimated_m2_s * 1e6).toFixed(3)} mm²/s</div>
              </div>
              <div className="metric-box">
                <div className="label">Inverse α Rel Error</div>
                <div className="value">{currentExpMetrics.alpha_rel_error_pct.toFixed(2)}%</div>
              </div>
            </>
          )}
          {selectedExp === 'heat1d' && currentExpMetrics?.seeds?.[0]?.lbfgs_metrics?.['1.0'] && (
            <div className="metric-box">
              <div className="label">Rel L2 @ t*=1.0 (Seed 0)</div>
              <div className="value">{currentExpMetrics.seeds[0].lbfgs_metrics['1.0'].rel_l2_pct.toFixed(2)}%</div>
            </div>
          )}
          {currentExpMetrics?.metrics?.['20.0s'] && (
            <div className="metric-box">
              <div className="label">Rel L2 @ 20s</div>
              <div className="value">{currentExpMetrics.metrics['20.0s'].rel_l2_pct.toFixed(2)}%</div>
            </div>
          )}
        </section>
      )}

      <div className="grid-2">
        <div className="card">
          <h2>3D Blade Thermal Field (Interactive Three.js)</h2>
          {fieldData?.experiment_id === 'heat3d' && fieldData?.surface_tris ? (
            <>
              <Blade3DViewer
                coordinates={fieldData.coordinates}
                surfaceTris={fieldData.surface_tris}
                values={activeValues}
                sensors={fieldData.sensors}
              />
              <div className="gradient-strip" />
              <div className="legend-bar">
                <span>{summaryStats ? summaryStats.min.toFixed(1) : '300'} °C (Cool)</span>
                <span>White spheres: Simulated thermocouples (sensors.csv)</span>
                <span>{summaryStats ? summaryStats.max.toFixed(1) : '900'} °C (Hot)</span>
              </div>
            </>
          ) : (
            <div style={{ color: '#9ca3af', padding: '40px 0', textAlign: 'center' }}>
              {loading
                ? 'Loading model field...'
                : 'Select the 3D Blade experiment above to inspect the interactive 3D Three.js mesh.'}
            </div>
          )}
        </div>

        <div className="card">
          <h2>PINN vs Numerical Reference Analysis (Plotly)</h2>
          <PlotlyChart data={plotConfig.data} layout={plotConfig.layout} />
        </div>
      </div>
    </div>
  );
}

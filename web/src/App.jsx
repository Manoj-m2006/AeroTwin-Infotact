import React, { useEffect, useMemo, useState } from 'react';
import Blade3DViewer from './components/Blade3DViewer';
import PlotlyChart from './components/PlotlyChart';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

export default function App() {
  const [health, setHealth] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [selectedExp, setSelectedExp] = useState('heat3d');
  const [timeVal, setTimeVal] = useState(20.0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fieldMode, setFieldMode] = useState('pinn');
  const [scaleMode, setScaleMode] = useState('auto');
  const [fieldData, setFieldData] = useState(null);
  const [metricsData, setMetricsData] = useState(null);
  const [selectedNode, setSelectedNode] = useState(0);
  const [timeSeries, setTimeSeries] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [loading, setLoading] = useState(false);

  const queryExp = selectedExp === 'inverse3d' ? 'heat3d' : selectedExp;
  const maxTime = queryExp === 'heat1d' ? 1.0 : 20.0;
  const timeStep = queryExp === 'heat1d' ? 0.05 : 1.0;

  // Initial health, experiments, and validation metrics fetch
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((data) => setHealth(data))
      .catch(() => setHealth({ status: 'offline' }));

    fetch(`${API_BASE}/experiments`)
      .then((r) => r.json())
      .then((data) => setExperiments(data))
      .catch(() => setErrorMsg('Backend API unreachable. Start FastAPI on port 8000.'));

    fetch(`${API_BASE}/metrics`)
      .then((r) => r.json())
      .then((data) => setMetricsData(data))
      .catch(() => {});
  }, []);

  // Playback timer
  useEffect(() => {
    if (!isPlaying) return undefined;
    const timer = setInterval(() => {
      setTimeVal((prev) => {
        const next = Number((prev + timeStep).toFixed(2));
        return next > maxTime ? 0 : next;
      });
    }, 650);
    return () => clearInterval(timer);
  }, [isPlaying, maxTime, timeStep]);

  // Fetch field data for current experiment & time
  useEffect(() => {
    const clampedT = Math.min(timeVal, maxTime);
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
  }, [queryExp, timeVal, maxTime]);

  // Fetch temperature-vs-time trajectory for selected node
  useEffect(() => {
    fetch(`${API_BASE}/timeseries/${queryExp}?node_index=${selectedNode}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => setTimeSeries(data))
      .catch(() => setTimeSeries(null));
  }, [queryExp, selectedNode]);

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

  const colorRange = useMemo(() => {
    if (!summaryStats) return [300, 900];
    if (scaleMode === 'physical' && queryExp !== 'heat1d' && fieldMode !== 'error') {
      return [300, 900];
    }
    return [summaryStats.min, summaryStats.max];
  }, [summaryStats, scaleMode, queryExp, fieldMode]);

  const inspectedInfo = useMemo(() => {
    if (!fieldData || selectedNode === null || !fieldData.coordinates[selectedNode]) return null;
    const pt = fieldData.coordinates[selectedNode];
    return {
      nodeIndex: selectedNode,
      coordText:
        pt.length === 1
          ? `x* = ${pt[0].toFixed(3)}`
          : pt.length === 2
            ? `(${(pt[0] * 1000).toFixed(1)}, ${(pt[1] * 1000).toFixed(1)}) mm`
            : `(${(pt[0] * 1000).toFixed(1)}, ${(pt[1] * 1000).toFixed(1)}, ${(pt[2] * 1000).toFixed(1)}) mm`,
      pinn: fieldData.pinn_values[selectedNode],
      ref: fieldData.reference_values[selectedNode],
      err: fieldData.abs_error[selectedNode],
      unit: fieldData.unit,
    };
  }, [fieldData, selectedNode]);

  // Primary comparison Plotly config
  const primaryPlot = useMemo(() => {
    if (!fieldData) return { data: [], layout: {} };

    if (fieldData.experiment_id === 'heat1d') {
      const xs = fieldData.coordinates.map((c) => c[0]);
      return {
        data: [
          { x: xs, y: fieldData.reference_values, name: 'FD Reference', mode: 'lines', line: { color: '#38bdf8', width: 3 } },
          { x: xs, y: fieldData.pinn_values, name: '1D PINN', mode: 'lines', line: { color: '#f59e0b', dash: 'dash', width: 2.5 } },
        ],
        layout: {
          title: `1D Temperature Profile at t* = ${fieldData.time_s.toFixed(2)}`,
          xaxis: { title: 'Dimensionless x*' },
          yaxis: { title: 'θ (dimensionless)' },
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
              cmin: colorRange[0],
              cmax: colorRange[1],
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
        title: `Spanwise Temperature vs z at t = ${fieldData.time_s.toFixed(1)} s`,
        xaxis: { title: 'Span z [mm]' },
        yaxis: { title: 'Temperature [°C]' },
      },
    };
  }, [fieldData, activeValues, fieldMode, colorRange]);

  // Temperature vs Time Plotly config
  const timeSeriesPlot = useMemo(() => {
    if (!timeSeries) return { data: [], layout: {} };
    return {
      data: [
        { x: timeSeries.times, y: timeSeries.reference_values, name: 'Reference (FD/FEM)', mode: 'lines+markers', line: { color: '#38bdf8', width: 2.5 }, marker: { size: 4 } },
        { x: timeSeries.times, y: timeSeries.pinn_values, name: 'PINN Prediction', mode: 'lines+markers', line: { color: '#f59e0b', dash: 'dash', width: 2.5 }, marker: { size: 4 } },
      ],
      layout: {
        title: `Temperature vs Time — ${timeSeries.location_label}`,
        xaxis: { title: timeSeries.experiment_id === 'heat1d' ? 't*' : 'Time [s]' },
        yaxis: { title: timeSeries.unit === 'degC' ? 'Temperature [°C]' : 'θ' },
      },
    };
  }, [timeSeries]);

  // Absolute Error Distribution histogram
  const errorHistPlot = useMemo(() => {
    if (!fieldData?.abs_error?.length) return { data: [], layout: {} };
    return {
      data: [
        {
          x: fieldData.abs_error,
          type: 'histogram',
          nbinsx: 24,
          marker: { color: '#38bdf8', line: { color: '#0f172a', width: 1 } },
        },
      ],
      layout: {
        title: `Absolute Error Distribution |PINN - Ref| (${fieldData.unit})`,
        xaxis: { title: `|Error| (${fieldData.unit})` },
        yaxis: { title: 'Node Count' },
      },
    };
  }, [fieldData]);

  const handleReset = () => {
    setIsPlaying(false);
    setTimeVal(maxTime);
    setFieldMode('pinn');
    setSelectedNode(0);
  };

  const currentExpMetrics = metricsData?.[selectedExp];

  return (
    <div className="layout">
      <header className="header">
        <div>
          <h1>AeroTwin — Turbine Blade Thermal Digital Twin</h1>
          <div className="header-sub">
            Physics-Informed Neural Networks validated against independent FDM &amp; FEM solvers
          </div>
        </div>
        <div className="header-badges">
          <span className={`badge-status ${health?.status === 'ok' ? 'badge-ok' : 'badge-err'}`}>
            API: {health?.status === 'ok' ? `Connected (${health.device.toUpperCase()})` : 'Disconnected'}
          </span>
          <span className="badge-sim">SIMULATED REFERENCE &amp; SYNTHETIC SENSORS</span>
        </div>
      </header>

      <section className="controls">
        <div className="control-group">
          <label htmlFor="exp-select">Experiment Stage</label>
          <select
            id="exp-select"
            value={selectedExp}
            onChange={(e) => {
              const val = e.target.value;
              setIsPlaying(false);
              setSelectedExp(val);
              setSelectedNode(0);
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
            <option value="error">Absolute Error |PINN - Ref|</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="scale-select">Color Scale Range</label>
          <select id="scale-select" value={scaleMode} onChange={(e) => setScaleMode(e.target.value)}>
            <option value="auto">Auto (Current Field Min–Max)</option>
            <option value="physical">Fixed Physical (300–900 °C)</option>
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="time-slider">
            Simulation Time: {queryExp === 'heat1d' ? `${Math.min(timeVal, 1.0).toFixed(2)} (t*)` : `${timeVal.toFixed(1)} s`}
          </label>
          <input
            id="time-slider"
            type="range"
            min={0}
            max={maxTime}
            step={timeStep}
            value={Math.min(timeVal, maxTime)}
            onChange={(e) => {
              setIsPlaying(false);
              setTimeVal(parseFloat(e.target.value));
            }}
          />
          <div className="playback-row">
            <button type="button" className="btn-primary" onClick={() => setIsPlaying((p) => !p)}>
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <button type="button" className="btn-ghost" onClick={handleReset}>
              Reset
            </button>
          </div>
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
                <div className="label">Inverse α (True: {(currentExpMetrics.alpha_true_m2_s * 1e6).toFixed(3)} mm²/s)</div>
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
          <h2>
            <span>3D Turbine Blade Thermal Field (Three.js)</span>
            <span style={{ fontSize: '0.75rem', color: '#94a3b8', fontWeight: 400 }}>
              Click blade to inspect node
            </span>
          </h2>
          {fieldData?.experiment_id === 'heat3d' && fieldData?.surface_tris ? (
            <>
              <Blade3DViewer
                coordinates={fieldData.coordinates}
                surfaceTris={fieldData.surface_tris}
                values={activeValues}
                sensors={fieldData.sensors}
                colorRange={colorRange}
                isErrorMode={fieldMode === 'error'}
                selectedNodeIndex={selectedNode}
                onSelectNode={(idx) => setSelectedNode(idx)}
              />
              <div className={fieldMode === 'error' ? 'gradient-strip-err' : 'gradient-strip'} />
              <div className="legend-bar">
                <span>{colorRange[0].toFixed(1)} {fieldData.unit}</span>
                <span>{((colorRange[0] + colorRange[1]) / 2).toFixed(1)} {fieldData.unit}</span>
                <span>{colorRange[1].toFixed(1)} {fieldData.unit}</span>
              </div>
              {inspectedInfo && (
                <div className="inspector-box">
                  <div><strong>Node:</strong> #{inspectedInfo.nodeIndex}</div>
                  <div><strong>Coords:</strong> {inspectedInfo.coordText}</div>
                  <div><strong>PINN:</strong> {inspectedInfo.pinn.toFixed(2)} {inspectedInfo.unit}</div>
                  <div><strong>FEM Ref:</strong> {inspectedInfo.ref.toFixed(2)} {inspectedInfo.unit}</div>
                  <div><strong>|Error|:</strong> {inspectedInfo.err.toFixed(2)} {inspectedInfo.unit}</div>
                </div>
              )}
            </>
          ) : (
            <div style={{ color: '#94a3b8', padding: '48px 16px', textAlign: 'center' }}>
              {loading
                ? 'Loading model field...'
                : '3D blade mesh is available for the [3D] Twisted Blade and [3D] Inverse experiments. Switch to 3D above to inspect the Three.js mesh, or use the Plotly charts to inspect 1D/2D fields.'}
            </div>
          )}
        </div>

        <div className="card">
          <h2>PINN vs Numerical Reference ({queryExp.toUpperCase()})</h2>
          <PlotlyChart data={primaryPlot.data} layout={primaryPlot.layout} />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Temperature vs Time at Selected Location</h2>
          <PlotlyChart data={timeSeriesPlot.data} layout={timeSeriesPlot.layout} />
        </div>

        <div className="card">
          <h2>Absolute Error Distribution</h2>
          <PlotlyChart data={errorHistPlot.data} layout={errorHistPlot.layout} />
        </div>
      </div>

      {currentExpMetrics?.metrics && (
        <div className="card">
          <h2>Validation Metrics Summary ({selectedExp})</h2>
          <table className="metrics-table">
            <thead>
              <tr>
                <th>Evaluation Time</th>
                <th>Rel L2 (%)</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>MaxAE</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(currentExpMetrics.metrics).map(([tKey, m]) => (
                <tr key={tKey}>
                  <td>{tKey}</td>
                  <td>{m.rel_l2_pct.toFixed(4)}%</td>
                  <td>{m.mae.toFixed(2)}</td>
                  <td>{m.rmse.toFixed(2)}</td>
                  <td>{m.max_ae.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

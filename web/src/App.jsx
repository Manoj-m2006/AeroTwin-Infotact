import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Blade3DViewer from './components/Blade3DViewer';
import PlotlyChart from './components/PlotlyChart';

const API_BASE = import.meta.env.VITE_API_URL || '/api';

const EXP_TABS = [
  { id: 'heat1d', label: '1D Slab' },
  { id: 'heat2d', label: '2D Airfoil' },
  { id: 'heat3d', label: '3D Blade' },
  { id: 'inverse3d', label: 'Inverse 3D' },
];

const FIELD_MODES = [
  { id: 'pinn', label: 'PINN' },
  { id: 'reference', label: 'Reference' },
  { id: 'error', label: '|Error|' },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [selectedExp, setSelectedExp] = useState('heat3d');
  const [bladeCase, setBladeCase] = useState('heat3d');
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

  // Interactive POST /predict point query state
  const [qx, setQx] = useState('40');
  const [qy, setQy] = useState('0');
  const [qz, setQz] = useState('60');
  const [qResult, setQResult] = useState(null);
  const [qError, setQError] = useState('');
  const [qLoading, setQLoading] = useState(false);

  const fieldCacheRef = useRef(new Map());
  const tsCacheRef = useRef(new Map());

  const queryExp = selectedExp === 'inverse3d' ? 'heat3d' : selectedExp === 'heat3d' ? bladeCase : selectedExp;
  const maxTime = queryExp === 'heat1d' ? 1.0 : 20.0;
  const timeStep = queryExp === 'heat1d' ? 0.05 : 1.0;
  const is3DView = queryExp === 'heat3d' || queryExp === 'heat3d_case002';

  // Initial health & metrics load
  useEffect(() => {
    const ctrl = new AbortController();
    fetch(`${API_BASE}/health`, { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => setHealth(data))
      .catch((err) => {
        if (err.name !== 'AbortError') setHealth({ status: 'offline' });
      });

    fetch(`${API_BASE}/metrics`, { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((data) => setMetricsData(data))
      .catch((err) => {
        if (err.name !== 'AbortError') {
          setErrorMsg('Backend API unreachable. Start FastAPI on port 8000.');
        }
      });

    return () => ctrl.abort();
  }, []);

  // Synchronized playback loop: advances only when current frame is not loading
  useEffect(() => {
    if (!isPlaying || loading) return undefined;
    const timer = setTimeout(() => {
      setTimeVal((prev) => {
        const next = Number((prev + timeStep).toFixed(2));
        return next > maxTime ? 0 : next;
      });
    }, 550);
    return () => clearTimeout(timer);
  }, [isPlaying, loading, timeVal, maxTime, timeStep]);

  // Cached + AbortController field fetch
  useEffect(() => {
    const clampedT = Number(Math.min(timeVal, maxTime).toFixed(2));
    const cacheKey = `${queryExp}:${clampedT}`;
    const cached = fieldCacheRef.current.get(cacheKey);
    if (cached) {
      setFieldData(cached);
      setLoading(false);
      setErrorMsg('');
      return undefined;
    }

    const ctrl = new AbortController();
    setLoading(true);
    setErrorMsg('');
    fetch(`${API_BASE}/field/${queryExp}?time_s=${clampedT}`, { signal: ctrl.signal })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => {
        fieldCacheRef.current.set(cacheKey, data);
        setFieldData(data);
        setLoading(false);
      })
      .catch((err) => {
        if (err.name === 'AbortError') return;
        setIsPlaying(false);
        setErrorMsg(`Failed to load ${queryExp} field: ${err.message}`);
        setLoading(false);
      });

    return () => ctrl.abort();
  }, [queryExp, timeVal, maxTime]);

  // Cached + AbortController timeseries fetch
  useEffect(() => {
    const cacheKey = `${queryExp}:${selectedNode}`;
    const cached = tsCacheRef.current.get(cacheKey);
    if (cached) {
      setTimeSeries(cached);
      return undefined;
    }

    const ctrl = new AbortController();
    fetch(`${API_BASE}/timeseries/${queryExp}?node_index=${selectedNode}`, { signal: ctrl.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) {
          tsCacheRef.current.set(cacheKey, data);
          setTimeSeries(data);
        }
      })
      .catch((err) => {
        if (err.name !== 'AbortError') setTimeSeries(null);
      });

    return () => ctrl.abort();
  }, [queryExp, selectedNode]);

  const activeValues = useMemo(() => {
    if (!fieldData) return [];
    if (fieldMode === 'reference') return fieldData.reference_values;
    if (fieldMode === 'error') return fieldData.abs_error;
    return fieldData.pinn_values;
  }, [fieldData, fieldMode]);

  const summaryStats = useMemo(() => {
    if (!activeValues.length) return null;
    let min = Infinity;
    let max = -Infinity;
    let sum = 0;
    for (let i = 0; i < activeValues.length; i += 1) {
      const v = activeValues[i];
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
    }
    return { min, max, mean: sum / activeValues.length };
  }, [activeValues]);

  const colorRange = useMemo(() => {
    if (!summaryStats) return [300, 900];
    if (scaleMode === 'physical' && queryExp !== 'heat1d' && fieldMode !== 'error') {
      return queryExp === 'heat3d_case002' ? [350, 1050] : [300, 900];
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
          ? `x*=${pt[0].toFixed(3)}`
          : pt.length === 2
            ? `(${(pt[0] * 1000).toFixed(1)}, ${(pt[1] * 1000).toFixed(1)}) mm`
            : `(${(pt[0] * 1000).toFixed(1)}, ${(pt[1] * 1000).toFixed(1)}, ${(pt[2] * 1000).toFixed(1)}) mm`,
      pinn: fieldData.pinn_values[selectedNode],
      ref: fieldData.reference_values[selectedNode],
      err: fieldData.abs_error[selectedNode],
    };
  }, [fieldData, selectedNode]);

  const primaryPlot = useMemo(() => {
    if (!fieldData) return { data: [], layout: {} };

    if (fieldData.experiment_id === 'heat1d') {
      const xs = fieldData.coordinates.map((c) => c[0]);
      return {
        data: [
          { x: xs, y: fieldData.reference_values, name: 'FD Reference', mode: 'lines', line: { color: '#38bdf8', width: 2.5 } },
          { x: xs, y: fieldData.pinn_values, name: '1D PINN', mode: 'lines', line: { color: '#f59e0b', dash: 'dash', width: 2.5 } },
        ],
        layout: {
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
              size: 6,
              colorbar: { title: fieldMode === 'error' ? '|ΔT| °C' : 'T °C', thickness: 12 },
            },
          },
        ],
        layout: {
          xaxis: { title: 'Chord x [mm]' },
          yaxis: { title: 'Thickness y [mm]', scaleanchor: 'x' },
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
        xaxis: { title: 'Blade Span z [mm]' },
        yaxis: { title: 'Temperature [°C]' },
      },
    };
  }, [fieldData, activeValues, fieldMode, colorRange]);

  const timeSeriesPlot = useMemo(() => {
    if (!timeSeries) return { data: [], layout: {} };
    return {
      data: [
        { x: timeSeries.times, y: timeSeries.reference_values, name: 'Reference', mode: 'lines+markers', line: { color: '#38bdf8', width: 2 }, marker: { size: 4 } },
        { x: timeSeries.times, y: timeSeries.pinn_values, name: 'PINN', mode: 'lines+markers', line: { color: '#f59e0b', dash: 'dash', width: 2 }, marker: { size: 4 } },
      ],
      layout: {
        xaxis: { title: timeSeries.experiment_id === 'heat1d' ? 'Dimensionless t*' : 'Time [s]' },
        yaxis: { title: timeSeries.unit === 'degC' ? 'Temperature [°C]' : 'θ' },
      },
    };
  }, [timeSeries]);

  const errorHistPlot = useMemo(() => {
    if (!fieldData?.abs_error?.length) return { data: [], layout: {} };
    return {
      data: [
        {
          x: fieldData.abs_error,
          type: 'histogram',
          nbinsx: 24,
          marker: { color: 'rgba(56, 189, 248, 0.78)', line: { color: '#05070c', width: 1 } },
        },
      ],
      layout: {
        xaxis: { title: `|PINN - Reference| (${fieldData.unit})` },
        yaxis: { title: 'Nodes' },
      },
    };
  }, [fieldData]);

  const handleSelectExperiment = useCallback((expId) => {
    setIsPlaying(false);
    setSelectedExp(expId);
    setSelectedNode(0);
    setTimeVal(expId === 'heat1d' ? 1.0 : 20.0);
  }, []);

  const handleReset = useCallback(() => {
    setIsPlaying(false);
    setTimeVal(maxTime);
    setFieldMode('pinn');
    setScaleMode('auto');
    setSelectedNode(0);
  }, [maxTime]);

  const handleSelectNode = useCallback((idx) => {
    setSelectedNode(idx);
  }, []);

  const handlePointPredict = useCallback((e) => {
    e.preventDefault();
    setQError('');
    setQResult(null);
    const xNum = parseFloat(qx);
    const yNum = parseFloat(qy);
    const zNum = parseFloat(qz);
    if (Number.isNaN(xNum) || (queryExp !== 'heat1d' && Number.isNaN(yNum)) || (is3DView && Number.isNaN(zNum))) {
      setQError('Enter valid numeric coordinates.');
      return;
    }
    const pts =
      queryExp === 'heat1d'
        ? [[xNum]]
        : queryExp === 'heat2d'
          ? [[xNum / 1000, yNum / 1000]]
          : [[xNum / 1000, yNum / 1000, zNum / 1000]];

    setQLoading(true);
    fetch(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ experiment_id: queryExp, time_s: Math.min(timeVal, maxTime), points: pts }),
    })
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body.detail || `HTTP ${r.status}`);
        return body;
      })
      .then((data) => {
        setQResult({ value: data.predictions[0], unit: data.unit, time: data.time_s });
        setQLoading(false);
      })
      .catch((err) => {
        setQError(err.message);
        setQLoading(false);
      });
  }, [qx, qy, qz, queryExp, is3DView, timeVal, maxTime]);

  const inverseConvPlot = useMemo(() => {
    const hist = metricsData?.inverse3d?.convergence_history;
    if (!hist?.length) return { data: [], layout: {} };
    const trueAlpha = metricsData.inverse3d.alpha_true_m2_s * 1e6;
    return {
      data: [
        { x: hist.map((h) => h.step), y: hist.map((h) => h.alpha_mm2_s), name: 'Estimated α', mode: 'lines', line: { color: '#f59e0b', width: 2.5 } },
        { x: [hist[0].step, hist[hist.length - 1].step], y: [trueAlpha, trueAlpha], name: 'Ground truth α', mode: 'lines', line: { color: '#38bdf8', dash: 'dash', width: 2 } },
      ],
      layout: {
        xaxis: { title: 'Optimization iteration' },
        yaxis: { title: 'Diffusivity α [mm²/s]' },
      },
    };
  }, [metricsData]);

  const inverseSensorPlot = useMemo(() => {
    const rows = metricsData?.inverse3d?.sensor_comparisons_tmax;
    if (!rows?.length) return { data: [], layout: {} };
    return {
      data: [
        { x: rows.map((r) => `${r.sensor_id} (${r.split})`), y: rows.map((r) => r.observed_C), name: 'Simulated sensor', type: 'bar', marker: { color: '#38bdf8' } },
        { x: rows.map((r) => `${r.sensor_id} (${r.split})`), y: rows.map((r) => r.predicted_C), name: 'Inverse PINN', type: 'bar', marker: { color: '#f59e0b' } },
      ],
      layout: {
        barmode: 'group',
        xaxis: { title: 'Virtual thermocouple (split)' },
        yaxis: { title: 'Temperature at t = 20 s [°C]' },
      },
    };
  }, [metricsData]);

  const inverseHConvPlot = useMemo(() => {
    const hist = metricsData?.inverse3d?.convergence_history;
    if (!hist?.length || hist[0].h_w_m2k === undefined) return { data: [], layout: {} };
    const trueH = metricsData.inverse3d.h_true_w_m2k;
    return {
      data: [
        { x: hist.map((h) => h.step), y: hist.map((h) => h.h_w_m2k), name: 'Estimated h_gas', mode: 'lines', line: { color: '#34d399', width: 2.5 } },
        { x: [hist[0].step, hist[hist.length - 1].step], y: [trueH, trueH], name: 'Ground truth h_gas', mode: 'lines', line: { color: '#38bdf8', dash: 'dash', width: 2 } },
      ],
      layout: {
        xaxis: { title: 'Optimization iteration' },
        yaxis: { title: 'h_gas [W/(m²·K)]' },
      },
    };
  }, [metricsData]);

  const currentExpMetrics = metricsData?.[selectedExp === 'heat3d' ? bladeCase : selectedExp];
  const isOffline = health?.status === 'offline';

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-name">AeroTwin</span>
            <span className="brand-sub">Thermal Digital Twin</span>
          </div>

          <nav className="segmented" aria-label="Experiment stage">
            {EXP_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`seg-btn ${selectedExp === tab.id ? 'seg-btn-active' : ''}`}
                onClick={() => handleSelectExperiment(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>

          <div className="status-group">
            <span className="status-inline">
              <span className={`dot ${health?.status === 'ok' ? 'dot-ok' : 'dot-err'}`} />
              {health?.status === 'ok' ? `${health.device.toUpperCase()} · Online` : 'API Offline'}
            </span>
            <span className="sim-note">Simulated FDM/FEM · Synthetic sensors</span>
          </div>
        </div>
      </header>

      <main className="page">
        <section className="control-strip">
          <div className="control-cluster">
            <span className="control-label">Field</span>
            <div className="segmented">
              {FIELD_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className={`seg-btn ${fieldMode === m.id ? 'seg-btn-active' : ''}`}
                  onClick={() => setFieldMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {selectedExp === 'heat3d' && (
              <>
                <span className="control-label" style={{ marginLeft: 8 }}>Case</span>
                <div className="segmented">
                  <button
                    type="button"
                    className={`seg-btn ${bladeCase === 'heat3d' ? 'seg-btn-active' : ''}`}
                    onClick={() => { setIsPlaying(false); setBladeCase('heat3d'); }}
                  >
                    Case 001 (Const)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${bladeCase === 'heat3d_case002' ? 'seg-btn-active' : ''}`}
                    onClick={() => { setIsPlaying(false); setBladeCase('heat3d_case002'); }}
                  >
                    Case 002 (k(T), cp(T))
                  </button>
                </div>
              </>
            )}

            {queryExp !== 'heat1d' && fieldMode !== 'error' && (
              <>
                <span className="control-label" style={{ marginLeft: 8 }}>Scale</span>
                <div className="segmented">
                  <button
                    type="button"
                    className={`seg-btn ${scaleMode === 'auto' ? 'seg-btn-active' : ''}`}
                    onClick={() => setScaleMode('auto')}
                  >
                    Auto
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${scaleMode === 'physical' ? 'seg-btn-active' : ''}`}
                    onClick={() => setScaleMode('physical')}
                  >
                    {queryExp === 'heat3d_case002' ? '350–1050 °C' : '300–900 °C'}
                  </button>
                </div>
              </>
            )}
          </div>

          <div className="time-cluster">
            <button
              type="button"
              className="btn-action"
              disabled={isOffline}
              onClick={() => setIsPlaying((p) => !p)}
            >
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <input
              aria-label="Simulation time"
              className="time-slider"
              type="range"
              min={0}
              max={maxTime}
              step={timeStep}
              disabled={isOffline}
              value={Math.min(timeVal, maxTime)}
              onChange={(e) => {
                setIsPlaying(false);
                setTimeVal(parseFloat(e.target.value));
              }}
            />
            <span className="time-readout mono">
              {queryExp === 'heat1d' ? `t*=${Math.min(timeVal, 1.0).toFixed(2)}` : `${timeVal.toFixed(1)} s`}
            </span>
            <button type="button" className="btn-subtle" onClick={handleReset}>
              Reset
            </button>
          </div>
        </section>

        {errorMsg && <div className="error-banner">{errorMsg}</div>}

        <section className="hero-section">
          <div className="section-head">
            <h1 className="section-title">
              {queryExp === 'heat3d_case002'
                ? '3D Twisted Blade — Case 002 (Temperature-Dependent k(T), cp(T))'
                : queryExp === 'heat3d'
                  ? '3D Twisted Blade — Case 001 (Constant Properties)'
                  : queryExp === 'heat2d'
                    ? '2D NACA 0012 Airfoil Thermal Field'
                    : '1D Transient Heat Conduction Profile'}
            </h1>
            <span className="section-hint">
              {loading
                ? 'Updating field…'
                : is3DView
                  ? 'Drag to orbit · Scroll to zoom · Click blade to inspect node'
                  : 'Real-time PINN vs numerical reference'}
            </span>
          </div>

          {is3DView && fieldData?.surface_tris ? (
            <Blade3DViewer
              coordinates={fieldData.coordinates}
              surfaceTris={fieldData.surface_tris}
              values={activeValues}
              sensors={fieldData.sensors}
              colorRange={colorRange}
              isErrorMode={fieldMode === 'error'}
              unit={fieldData.unit}
              selectedNodeIndex={selectedNode}
              inspectedInfo={inspectedInfo}
              onSelectNode={handleSelectNode}
            />
          ) : (
            <div className="stage-2d-wrap">
              {fieldData ? (
                <PlotlyChart data={primaryPlot.data} layout={primaryPlot.layout} height={440} />
              ) : (
                <div style={{ color: '#6b7280', padding: '160px 0', textAlign: 'center', fontSize: '0.88rem' }}>
                  {loading ? 'Loading simulation field…' : 'No field data available.'}
                </div>
              )}
            </div>
          )}
        </section>

        {summaryStats && (
          <section className="telemetry-ribbon">
            <div className="telemetry-item">
              <div className="telemetry-label">Field Min ({fieldData?.unit})</div>
              <div className="telemetry-val mono">{summaryStats.min.toFixed(2)}</div>
            </div>
            <div className="telemetry-item">
              <div className="telemetry-label">Field Mean ({fieldData?.unit})</div>
              <div className="telemetry-val mono">{summaryStats.mean.toFixed(2)}</div>
            </div>
            <div className="telemetry-item">
              <div className="telemetry-label">Field Max ({fieldData?.unit})</div>
              <div className="telemetry-val mono">{summaryStats.max.toFixed(2)}</div>
            </div>
            {selectedExp === 'inverse3d' && currentExpMetrics?.alpha_estimated_m2_s && (
              <>
                <div className="telemetry-item">
                  <div className="telemetry-label">Estimated α (True {(currentExpMetrics.alpha_true_m2_s * 1e6).toFixed(3)})</div>
                  <div className="telemetry-val mono">{(currentExpMetrics.alpha_estimated_m2_s * 1e6).toFixed(3)} mm²/s</div>
                </div>
                <div className="telemetry-item">
                  <div className="telemetry-label">α Rel Error</div>
                  <div className="telemetry-val mono">{currentExpMetrics.alpha_rel_error_pct.toFixed(2)}%</div>
                </div>
                {currentExpMetrics.h_estimated_w_m2k !== undefined && (
                  <div className="telemetry-item">
                    <div className="telemetry-label">Estimated h_gas (True {currentExpMetrics.h_true_w_m2k})</div>
                    <div className="telemetry-val mono">{currentExpMetrics.h_estimated_w_m2k.toFixed(1)} W/m²K</div>
                  </div>
                )}
              </>
            )}
            {selectedExp === 'heat1d' && currentExpMetrics?.seeds?.[0]?.lbfgs_metrics?.['1.0'] && (
              <div className="telemetry-item">
                <div className="telemetry-label">Rel L2 @ t*=1.0 (Seed 0)</div>
                <div className="telemetry-val mono">{currentExpMetrics.seeds[0].lbfgs_metrics['1.0'].rel_l2_pct.toFixed(2)}%</div>
              </div>
            )}
            {currentExpMetrics?.metrics?.['20.0s'] && (
              <div className="telemetry-item">
                <div className="telemetry-label">Rel L2 @ 20s</div>
                <div className="telemetry-val mono">{currentExpMetrics.metrics['20.0s'].rel_l2_pct.toFixed(2)}%</div>
              </div>
            )}
          </section>
        )}

        <section className="analysis-grid">
          <div className="chart-block">
            <div className="section-head">
              <h2 className="section-title">Temperature vs Time</h2>
              <span className="section-hint mono">{timeSeries?.location_label || 'Loading…'}</span>
            </div>
            <PlotlyChart data={timeSeriesPlot.data} layout={timeSeriesPlot.layout} height={310} />
          </div>

          <div className="chart-block">
            <div className="section-head">
              <h2 className="section-title">Absolute Error Distribution</h2>
              <span className="section-hint">|PINN − Reference|</span>
            </div>
            <PlotlyChart data={errorHistPlot.data} layout={errorHistPlot.layout} height={310} />
          </div>

          {is3DView && (
            <div className="chart-block chart-block-full">
              <div className="section-head">
                <h2 className="section-title">Spanwise Temperature Profile (z-axis)</h2>
                <span className="section-hint">3D FEM Reference vs 3D PINN across 1,273 blade nodes</span>
              </div>
              <PlotlyChart data={primaryPlot.data} layout={primaryPlot.layout} height={300} />
            </div>
          )}

          {selectedExp === 'inverse3d' && metricsData?.inverse3d?.convergence_history && (
            <>
              <div className="chart-block">
                <div className="section-head">
                  <h2 className="section-title">Inverse Diffusivity Convergence</h2>
                  <span className="section-hint">Joint PDE + sparse train-sensor optimization</span>
                </div>
                <PlotlyChart data={inverseConvPlot.data} layout={inverseConvPlot.layout} height={300} />
              </div>

              {inverseHConvPlot.data.length > 0 && (
                <div className="chart-block">
                  <div className="section-head">
                    <h2 className="section-title">Inverse h_gas Convergence</h2>
                    <span className="section-hint">Simultaneous convective coefficient recovery</span>
                  </div>
                  <PlotlyChart data={inverseHConvPlot.data} layout={inverseHConvPlot.layout} height={300} />
                </div>
              )}

              <div className="chart-block chart-block-full">
                <div className="section-head">
                  <h2 className="section-title">Simulated Sensors vs Inverse PINN (t = 20 s)</h2>
                  <span className="section-hint">Train / Val / Test splits (sensors.csv)</span>
                </div>
                <PlotlyChart data={inverseSensorPlot.data} layout={inverseSensorPlot.layout} height={300} />
              </div>
            </>
          )}

          <div className="chart-block chart-block-full">
            <div className="section-head">
              <h2 className="section-title">Direct PINN Point Query</h2>
              <span className="section-hint">Evaluate checkpoint via POST /predict at current time</span>
            </div>
            <form className="query-bar" onSubmit={handlePointPredict}>
              <label className="control-label">
                {queryExp === 'heat1d' ? 'x*' : 'x [mm]'}
                <input className="query-input" style={{ marginLeft: 6 }} value={qx} onChange={(e) => setQx(e.target.value)} />
              </label>
              {queryExp !== 'heat1d' && (
                <label className="control-label">
                  y [mm]
                  <input className="query-input" style={{ marginLeft: 6 }} value={qy} onChange={(e) => setQy(e.target.value)} />
                </label>
              )}
              {is3DView && (
                <label className="control-label">
                  z [mm]
                  <input className="query-input" style={{ marginLeft: 6 }} value={qz} onChange={(e) => setQz(e.target.value)} />
                </label>
              )}
              <button type="submit" className="btn-action" disabled={qLoading || isOffline}>
                {qLoading ? 'Predicting…' : 'Predict'}
              </button>
              {qResult && (
                <span className="query-result mono">
                  Predicted: <strong>{qResult.value.toFixed(3)} {qResult.unit}</strong> @ {qResult.time.toFixed(2)}
                </span>
              )}
              {qError && <span className="query-err">{qError}</span>}
            </form>
          </div>

          {currentExpMetrics?.metrics && (
            <div className="chart-block chart-block-full">
              <div className="section-head">
                <h2 className="section-title">Validation Metrics ({selectedExp})</h2>
                <span className="section-hint">Evaluated against independent numerical reference</span>
              </div>
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Rel L2 (%)</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>MaxAE</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(currentExpMetrics.metrics).map(([tKey, m]) => (
                    <tr key={tKey}>
                      <td className="mono">{tKey}</td>
                      <td className="mono">{m.rel_l2_pct.toFixed(4)}%</td>
                      <td className="mono">{m.mae.toFixed(2)}</td>
                      <td className="mono">{m.rmse.toFixed(2)}</td>
                      <td className="mono">{m.max_ae.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>
    </>
  );
}

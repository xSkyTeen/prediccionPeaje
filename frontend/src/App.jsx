import React, { useState, useEffect, useMemo, useCallback } from 'react'
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
  Cell,
} from 'recharts'
import {
  Navigation,
  Sparkles,
  BarChart3,
  Activity,
  Cpu,
  Calendar,
  MapPin,
  TrendingUp,
  ShieldCheck,
  Search,
  Layers,
  Globe,
  RefreshCw,
} from 'lucide-react'
import {
  AnimatedNumber,
  HighwayTollVisualizer,
  FeaturePipelineAnimator,
} from './components/TrafficAnimations'
import { SpringButton, SegmentedControl } from './components/SpringControl'
import ModelInfoTab from './components/ModelInfoTab'
import MonitoringTab from './components/MonitoringTab'
import { TRANSLATIONS } from './i18n'

const FEATURED_TOLLS = ['Camaná', 'Ica', 'Caracoto', 'Aguas Claras', 'Mocce', 'Chicama']

export default function App() {
  const [lang, setLang] = useState('en')
  const t = TRANSLATIONS[lang] || TRANSLATIONS.en

  const [activeTab, setActiveTab] = useState('predict')
  const [tolls, setTolls] = useState([])
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedToll, setSelectedToll] = useState('Camaná')
  const [year, setYear] = useState(2026)
  const [month, setMonth] = useState(6)
  const [historyWindow, setHistoryWindow] = useState(36)

  const [prediction, setPrediction] = useState(null)
  const [tollHistory, setTollHistory] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [monitoring, setMonitoring] = useState(null)
  const [health, setHealth] = useState(null)

  const [isPredicting, setIsPredicting] = useState(false)
  const [isRefreshingMon, setIsRefreshingMon] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)

  const fetchMonitoringAndHealth = useCallback(async () => {
    setIsRefreshingMon(true)
    try {
      const [hRes, mRes] = await Promise.all([fetch('/health'), fetch('/monitoring')])
      if (hRes.ok) setHealth(await hRes.json())
      if (mRes.ok) setMonitoring(await mRes.json())
    } catch (err) {
      console.error('Error fetching monitoring:', err)
    } finally {
      setIsRefreshingMon(false)
    }
  }, [])

  const runPrediction = useCallback(
    async (tollName, targetYear, targetMonth) => {
      setIsPredicting(true)
      setErrorMsg(null)
      try {
        const [predRes, histRes] = await Promise.all([
          fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              toll: tollName,
              year: Number(targetYear),
              month: Number(targetMonth),
            }),
          }),
          fetch(`/history/${encodeURIComponent(tollName)}`),
        ])

        if (!predRes.ok) {
          const errBody = await predRes.json().catch(() => ({}))
          throw new Error(errBody.detail || `Prediction failed (${predRes.status})`)
        }
        const predData = await predRes.json()
        setPrediction(predData)

        if (histRes.ok) {
          setTollHistory(await histRes.json())
        }
        fetchMonitoringAndHealth()
      } catch (err) {
        setErrorMsg(err.message)
      } finally {
        setIsPredicting(false)
      }
    },
    [fetchMonitoringAndHealth]
  )

  useEffect(() => {
    async function init() {
      try {
        const [tRes, infoRes] = await Promise.all([fetch('/tolls'), fetch('/model-info')])
        if (tRes.ok) setTolls(await tRes.json())
        if (infoRes.ok) setModelInfo(await infoRes.json())
      } catch (e) {
        console.error('Initialization error:', e)
      }
      await runPrediction('Camaná', 2026, 6)
    }
    init()
  }, [runPrediction])

  const filteredTolls = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return tolls
    return tolls.filter(
      (item) =>
        item.name.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.code.toLowerCase().includes(q)
    )
  }, [tolls, searchQuery])

  // Immediate interactive selection handlers (optimistic UI + instant forecast)
  const handleSelectToll = (tollName) => {
    setSelectedToll(tollName)
    runPrediction(tollName, year, month)
  }

  const handleSelectYear = (nextYear) => {
    setYear(nextYear)
    runPrediction(selectedToll, nextYear, month)
  }

  const handleSelectMonth = (nextMonth) => {
    setMonth(nextMonth)
    runPrediction(selectedToll, year, nextMonth)
  }

  const chartData = useMemo(() => {
    if (!tollHistory?.points) return []
    const pts = historyWindow > 0 ? tollHistory.points.slice(-historyWindow) : tollHistory.points
    const map = new Map()

    pts.forEach((p) => {
      map.set(p.period, {
        period: p.period,
        historical: p.flow,
        predicted: null,
        band: null,
      })
    })

    if (prediction) {
      if (prediction.type === 'forecast' && prediction.forecast_path?.length) {
        const lastHist = pts[pts.length - 1]
        if (lastHist && map.has(lastHist.period)) {
          const entry = map.get(lastHist.period)
          entry.predicted = lastHist.flow
          entry.band = [lastHist.flow, lastHist.flow]
        }
        prediction.forecast_path.forEach((fp) => {
          map.set(fp.period, {
            period: fp.period,
            historical: null,
            predicted: fp.flow,
            lower: fp.lower,
            upper: fp.upper,
            band: [fp.lower, fp.upper],
          })
        })
      } else if (prediction.type === 'backtest') {
        const existing = map.get(prediction.period) || {
          period: prediction.period,
          historical: prediction.actual_flow,
        }
        existing.predicted = prediction.predicted_flow
        existing.lower = prediction.lower
        existing.upper = prediction.upper
        existing.band = [prediction.lower, prediction.upper]
        map.set(prediction.period, existing)
      }
    }

    return Array.from(map.values()).sort((a, b) => a.period.localeCompare(b.period))
  }, [tollHistory, prediction, historyWindow])

  const yoyDeltaPct = useMemo(() => {
    if (!prediction?.same_month_last_year) return null
    return (
      ((prediction.predicted_flow - prediction.same_month_last_year) /
        prediction.same_month_last_year) *
      100
    ).toFixed(1)
  }, [prediction])

  const momDeltaPct = useMemo(() => {
    if (!prediction?.last_observed_flow) return null
    return (
      ((prediction.predicted_flow - prediction.last_observed_flow) /
        prediction.last_observed_flow) *
      100
    ).toFixed(1)
  }, [prediction])

  return (
    <>
      <div className="bg-grid" />
      <div className="app-shell">
        {/* Functional Layer Topbar: Apple HIG Liquid Glass */}
        <header className="topbar">
          <div className="brand">
            <div className="brand-icon">
              <Navigation size={22} />
            </div>
            <div>
              <div className="brand-title">
                <span>Toll Flow Peru</span>
                <span className="brand-badge">MLOps v1.0</span>
              </div>
              <div className="brand-sub">{t.brandSubtitle}</div>
            </div>
          </div>

          {/* Primary Navigation Segmented Control (segmented-controls.md) */}
          <SegmentedControl
            id="main-nav"
            ariaLabel="Primary navigation"
            value={activeTab}
            onChange={setActiveTab}
            options={[
              { value: 'predict', label: t.tabs.predict, icon: Sparkles },
              { value: 'model', label: t.tabs.model, icon: Cpu },
              { value: 'monitoring', label: t.tabs.monitoring, icon: Activity },
            ]}
          />

          {/* Language Switcher (EN / ES) + Live Health Status */}
          <div className="status-cluster">
            <SegmentedControl
              id="lang-switch"
              size="sm"
              ariaLabel="Language selector"
              value={lang}
              onChange={setLang}
              options={[
                { value: 'en', label: 'EN · English', icon: Globe },
                { value: 'es', label: 'ES · Español' },
              ]}
            />
            <div className="status-pill">
              <span className="pulse-dot" />
              <span>
                API: {health?.status === 'ok' ? t.apiHealthy : t.apiOnline} ·{' '}
                {modelInfo?.version || 'GradientBoosting'}
              </span>
            </div>
          </div>
        </header>

        {/* Tab 1: Interactive Predictor */}
        {activeTab === 'predict' && (
          <div className="predict-layout">
            {/* Left Control Panel */}
            <aside className="card card-glow-cyan">
              <div className="card-header">
                <div>
                  <div className="card-title">
                    <MapPin size={18} color="#0d847d" />
                    <span>{t.forecastParams}</span>
                  </div>
                  <div className="card-subtitle">
                    {t.forecastParamsSub.replace('{count}', tolls.length || 73)}
                  </div>
                </div>
              </div>

              {/* Featured Quick Chips with Spring Physics */}
              <div className="field-group">
                <div className="field-label">
                  <span>{t.featuredTolls}</span>
                  <span style={{ color: '#0d847d' }}>{t.quickSelect}</span>
                </div>
                <div className="quick-chips">
                  {FEATURED_TOLLS.map((name) => (
                    <SpringButton
                      key={name}
                      className={`chip ${selectedToll === name ? 'active' : ''}`}
                      ariaPressed={selectedToll === name}
                      onClick={() => handleSelectToll(name)}
                    >
                      {name}
                    </SpringButton>
                  ))}
                </div>
              </div>

              {/* Searchable 73 Toll Plant Selector */}
              <div className="field-group">
                <div className="field-label">
                  <span>
                    {t.tollPlantLabel
                      .replace('{filtered}', filteredTolls.length)
                      .replace('{total}', tolls.length || 73)}
                  </span>
                </div>
                <div style={{ position: 'relative' }}>
                  <Search
                    size={15}
                    color="#386b68"
                    style={{
                      position: 'absolute',
                      left: 11,
                      top: '50%',
                      transform: 'translateY(-50%)',
                    }}
                  />
                  <input
                    type="text"
                    className="search-input"
                    style={{ paddingLeft: 34 }}
                    placeholder={t.searchPlaceholder}
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                </div>

                <div className="toll-list-box" role="listbox" aria-label="Toll Plant Selector">
                  {filteredTolls.map((item) => {
                    const isSel = item.name === selectedToll || item.code === selectedToll
                    return (
                      <SpringButton
                        key={item.code}
                        scaleHover={1.008}
                        scaleTap={0.98}
                        className={`toll-option ${isSel ? 'selected' : ''}`}
                        ariaPressed={isSel}
                        onClick={() => handleSelectToll(item.name)}
                      >
                        <div>
                          <div>{item.name}</div>
                          <div style={{ fontSize: '0.72rem', color: '#386b68', fontWeight: 500 }}>
                            {item.department} · {item.operator}
                          </div>
                        </div>
                        <div className="toll-option-meta">
                          {(item.last_flow / 1000).toFixed(1)}k/mo
                        </div>
                      </SpringButton>
                    )
                  })}
                </div>
              </div>

              {/* Year Selector as Apple HIG Segmented Control */}
              <div className="field-group">
                <div className="field-label">
                  <span>{t.targetYear}</span>
                  <span style={{ fontSize: '0.72rem', color: '#0d847d' }}>
                    {year <= 2025 || (year === 2026 && month <= 3)
                      ? t.backtestMode
                      : t.recursiveMode}
                  </span>
                </div>
                <div style={{ display: 'flex' }}>
                  <SegmentedControl
                    id="year-seg"
                    ariaLabel={t.targetYear}
                    value={year}
                    onChange={handleSelectYear}
                    options={[
                      { value: 2025, label: '2025' },
                      { value: 2026, label: '2026' },
                      { value: 2027, label: '2027' },
                    ]}
                  />
                </div>
              </div>

              {/* Month Selector with Spring Physics */}
              <div className="field-group">
                <div className="field-label">
                  <span>{t.targetMonth}</span>
                  <span style={{ fontSize: '0.7rem', color: '#b45309' }}>
                    {t.highSeasonLegend}
                  </span>
                </div>
                <div className="month-grid">
                  {t.months.map((m) => (
                    <SpringButton
                      key={m.num}
                      className={`month-btn ${month === m.num ? 'active' : ''}`}
                      ariaPressed={month === m.num}
                      onClick={() => handleSelectMonth(m.num)}
                      title={`${m.full}${m.high ? ' (High Season)' : ''}`}
                    >
                      {m.high && <span className="high-season-dot" />}
                      {m.short}
                    </SpringButton>
                  ))}
                </div>
              </div>

              {/* Primary Prominent Button (buttons.md › Style & Mobile Activity Indicator) */}
              <SpringButton
                className="predict-btn"
                disabled={isPredicting}
                scaleTap={0.96}
                scaleHover={1.015}
                onClick={() => runPrediction(selectedToll, year, month)}
              >
                {isPredicting ? <RefreshCw size={18} /> : <Sparkles size={18} />}
                <span>{isPredicting ? t.predictingBtn : t.predictBtn}</span>
              </SpringButton>

              {errorMsg && (
                <div
                  style={{
                    marginTop: 12,
                    padding: '10px 12px',
                    borderRadius: 10,
                    background: '#ffe4e6',
                    border: '1px solid #fda4af',
                    color: '#be123c',
                    fontSize: '0.8rem',
                    fontWeight: 600,
                  }}
                >
                  {errorMsg}
                </div>
              )}
            </aside>

            {/* Right Main Visualization Area */}
            <div>
              {/* 4 Animated KPI Cards */}
              <div className="kpi-grid">
                <div className="kpi-card" style={{ borderColor: '#5cd6ce' }}>
                  <div className="kpi-label">
                    <span>{t.kpiPredicted}</span>
                    <Sparkles size={15} color="#0d847d" />
                  </div>
                  <div className="kpi-value" style={{ color: '#0d847d' }}>
                    <AnimatedNumber value={prediction?.predicted_flow || 0} />
                  </div>
                  <div className="kpi-foot">
                    <span>
                      {t.kpiVehiclesIn.replace(
                        '{period}',
                        prediction?.period || `${year}-${String(month).padStart(2, '0')}`
                      )}
                    </span>
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">
                    <span>{t.kpiConfidence}</span>
                    <ShieldCheck size={15} color="#14a39b" />
                  </div>
                  <div className="kpi-value" style={{ fontSize: '1.18rem', marginTop: 10, color: '#084c48' }}>
                    <AnimatedNumber value={prediction?.lower || 0} /> –{' '}
                    <AnimatedNumber value={prediction?.upper || 0} />
                  </div>
                  <div className="kpi-foot">
                    <span>
                      {prediction?.type === 'forecast'
                        ? t.kpiHorizon.replace('{h}', prediction?.horizon_months)
                        : t.kpiObservedActual.replace(
                            '{val}',
                            prediction?.actual_flow?.toLocaleString() || '—'
                          )}
                    </span>
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">
                    <span>{t.kpiYoY}</span>
                    <TrendingUp size={15} color="#0d847d" />
                  </div>
                  <div className="kpi-value">
                    {prediction?.same_month_last_year ? (
                      <AnimatedNumber value={prediction.same_month_last_year} />
                    ) : (
                      '—'
                    )}
                  </div>
                  <div className="kpi-foot">
                    {yoyDeltaPct !== null && (
                      <span className={Number(yoyDeltaPct) >= 0 ? 'badge-up' : 'badge-down'}>
                        {Number(yoyDeltaPct) >= 0 ? `+${yoyDeltaPct}%` : `${yoyDeltaPct}%`} YoY
                      </span>
                    )}
                    <span>{t.kpiLag12Ref}</span>
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">
                    <span>
                      {t.kpiLastObs.replace(
                        '{period}',
                        prediction?.last_observed_period || '2026-03'
                      )}
                    </span>
                    <Calendar size={15} color="#b45309" />
                  </div>
                  <div className="kpi-value" style={{ color: '#084c48' }}>
                    <AnimatedNumber value={prediction?.last_observed_flow || 0} />
                  </div>
                  <div className="kpi-foot">
                    {momDeltaPct !== null && (
                      <span className={Number(momDeltaPct) >= 0 ? 'badge-up' : 'badge-down'}>
                        {Number(momDeltaPct) >= 0 ? `+${momDeltaPct}%` : `${momDeltaPct}%`}{' '}
                        {t.kpiVsMar}
                      </span>
                    )}
                    <span>{prediction?.department}</span>
                  </div>
                </div>
              </div>

              {/* Animated Highway Toll Plaza Telemetry Stage */}
              <HighwayTollVisualizer prediction={prediction} isPredicting={isPredicting} t={t} />

              {/* Interactive Chart: Historical Flow vs. Prediction */}
              <div className="card">
                <div className="card-header" style={{ flexWrap: 'wrap' }}>
                  <div>
                    <div className="card-title">
                      <BarChart3 size={18} color="#0d847d" />
                      <span>
                        {t.chartTitle} — {prediction?.toll_name || selectedToll} (
                        {prediction?.toll_code})
                      </span>
                    </div>
                    <div className="card-subtitle">{t.chartSub}</div>
                  </div>

                  <SegmentedControl
                    id="hist-window"
                    size="sm"
                    ariaLabel="History range selector"
                    value={historyWindow}
                    onChange={setHistoryWindow}
                    options={[
                      { value: 24, label: '24M' },
                      { value: 36, label: '36M' },
                      { value: 60, label: '60M' },
                      { value: 0, label: t.rangeAll },
                    ]}
                  />
                </div>

                <div style={{ height: 325 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={chartData} margin={{ top: 12, right: 20, left: 8, bottom: 10 }}>
                      <defs>
                        <linearGradient id="histGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#2bb5ad" stopOpacity={0.38} />
                          <stop offset="95%" stopColor="#2bb5ad" stopOpacity={0.03} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                      <XAxis dataKey="period" tick={{ fill: '#386b68', fontSize: 11 }} minTickGap={22} />
                      <YAxis
                        tick={{ fill: '#386b68', fontSize: 11 }}
                        tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                      />
                      <Tooltip
                        contentStyle={{
                          background: '#faffff',
                          border: '1px solid #2bb5ad',
                          borderRadius: 12,
                          fontSize: '0.8rem',
                          color: '#072a28',
                          boxShadow: '0 8px 24px rgba(7,42,40,0.12)',
                        }}
                        formatter={(val, name) => {
                          if (Array.isArray(val)) {
                            return [
                              `${val[0].toLocaleString()} – ${val[1].toLocaleString()} veh`,
                              t.confidenceBand,
                            ]
                          }
                          return [Number(val).toLocaleString() + ` ${t.vehiclesUnit}`, name]
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <ReferenceLine
                        x={prediction?.last_observed_period || '2026-03'}
                        stroke="#d97706"
                        strokeDasharray="4 4"
                        label={{
                          value: t.lastObsRef,
                          fill: '#b45309',
                          fontSize: 11,
                          fontWeight: 600,
                          position: 'insideTopLeft',
                        }}
                      />
                      <Area
                        type="monotone"
                        dataKey="band"
                        name={t.confidenceBand}
                        fill="rgba(13, 132, 125, 0.22)"
                        stroke="none"
                      />
                      <Area
                        type="monotone"
                        dataKey="historical"
                        name={t.histFlowName}
                        stroke="#14a39b"
                        strokeWidth={2.4}
                        fill="url(#histGrad)"
                        animationDuration={550}
                      />
                      <Line
                        type="monotone"
                        dataKey="predicted"
                        name={t.modelForecastName}
                        stroke="#072a28"
                        strokeWidth={3}
                        strokeDasharray="6 4"
                        dot={{ r: 4, fill: '#0d847d', stroke: '#faffff', strokeWidth: 1.5 }}
                        activeDot={{ r: 6 }}
                        animationDuration={600}
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Seasonality Profile + Recursive Forecast Step Breakdown */}
              <div className="grid-2" style={{ marginTop: 18 }}>
                <div className="card">
                  <div className="card-header">
                    <div>
                      <div className="card-title">
                        <Calendar size={17} color="#0d847d" />
                        <span>
                          {t.seasonalityTitle} ({prediction?.toll_name || selectedToll})
                        </span>
                      </div>
                      <div className="card-subtitle">
                        {t.seasonalitySub.replace('{month}', month)}
                      </div>
                    </div>
                  </div>
                  <div style={{ height: 195 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={tollHistory?.seasonality || []}
                        margin={{ top: 8, right: 12, left: 4, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.12)" />
                        <XAxis
                          dataKey="month"
                          tick={{ fill: '#386b68', fontSize: 11 }}
                          tickFormatter={(m) => t.months[m - 1]?.short || m}
                        />
                        <YAxis
                          tick={{ fill: '#386b68', fontSize: 11 }}
                          tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`}
                        />
                        <Tooltip
                          contentStyle={{
                            background: '#faffff',
                            border: '1px solid #2bb5ad',
                            borderRadius: 10,
                            color: '#072a28',
                          }}
                          formatter={(v) => [
                            Number(v).toLocaleString() + ` ${t.avgVehicles}`,
                            t.histMean,
                          ]}
                          labelFormatter={(m) => t.months[m - 1]?.full || `M${m}`}
                        />
                        <Bar dataKey="avg_flow" radius={[5, 5, 0, 0]}>
                          {(tollHistory?.seasonality || []).map((entry) => (
                            <Cell
                              key={entry.month}
                              fill={
                                entry.month === Number(month)
                                  ? '#0d847d'
                                  : [1, 2, 7, 12].includes(entry.month)
                                  ? '#2bb5ad'
                                  : '#99e6df'
                              }
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <div>
                      <div className="card-title">
                        <Layers size={17} color="#0d847d" />
                        <span>
                          {t.horizonTitle} ({prediction?.forecast_path?.length || 1}{' '}
                          {prediction?.forecast_path?.length > 1
                            ? t.horizonSteps
                            : t.horizonStep}
                          )
                        </span>
                      </div>
                      <div className="card-subtitle">{t.horizonSub}</div>
                    </div>
                  </div>
                  <div style={{ maxHeight: 195, overflowY: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>{t.colPeriod}</th>
                          <th>{t.colPredictedFlow}</th>
                          <th>{t.colConfRange}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(prediction?.forecast_path || []).map((step, i, arr) => (
                          <tr
                            key={step.period}
                            className={i === arr.length - 1 ? 'highlight-row' : ''}
                          >
                            <td className="mono" style={{ fontWeight: 700 }}>
                              {step.period}
                            </td>
                            <td className="mono" style={{ color: '#0d847d', fontWeight: 800 }}>
                              {step.flow.toLocaleString()} veh
                            </td>
                            <td className="mono" style={{ fontSize: '0.76rem', color: '#386b68' }}>
                              [{step.lower.toLocaleString()} – {step.upper.toLocaleString()}]
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {/* 11-Feature Auto-Engineering Pipeline Animator */}
              <FeaturePipelineAnimator prediction={prediction} t={t} />
            </div>
          </div>
        )}

        {/* Tab 2: Model Info */}
        {activeTab === 'model' && <ModelInfoTab modelInfo={modelInfo} t={t} />}

        {/* Tab 3: Monitoring & Drift */}
        {activeTab === 'monitoring' && (
          <MonitoringTab
            monitoring={monitoring}
            health={health}
            onRefresh={fetchMonitoringAndHealth}
            isRefreshing={isRefreshingMon}
            t={t}
          />
        )}
      </div>
    </>
  )
}

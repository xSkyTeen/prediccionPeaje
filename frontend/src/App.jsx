import React, { useState, useEffect, useMemo, useCallback } from 'react'
import {
  ResponsiveContainer,
  ComposedChart,
  Area,
  Line,
  ScatterChart,
  Scatter,
  ZAxis,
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
  MapPin,
  ShieldAlert,
  ShieldCheck,
  Search,
  Layers,
  Globe,
  RefreshCw,
  Database,
  Compass,
  Sliders,
  Truck,
} from 'lucide-react'
import {
  AnimatedNumber,
  HighwayTollVisualizer,
  FeaturePipelineAnimator,
} from './components/TrafficAnimations'
import { SpringButton, SegmentedControl } from './components/SpringControl'
import ModelInfoTab from './components/ModelInfoTab'
import MonitoringTab from './components/MonitoringTab'
import DataMaintenanceTab from './components/DataMaintenanceTab'
import { TRANSLATIONS } from './i18n'

const FEATURED_TOLLS = ['Camaná', 'Huarmey', 'Ica', 'Caracoto', 'Pedro Ruiz', 'Utcubamba (Bagua)']

export default function App() {
  const [lang, setLang] = useState('en')
  const t = TRANSLATIONS[lang] || TRANSLATIONS.en

  const [activeTab, setActiveTab] = useState('predict')
  const [tolls, setTolls] = useState([])
  const [clustersData, setClustersData] = useState(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedToll, setSelectedToll] = useState('Camaná')
  const [year, setYear] = useState(2026)
  const [month, setMonth] = useState(3)
  const [historyWindow, setHistoryWindow] = useState(0)

  // What-If Anomaly Simulator state
  const [shockPreset, setShockPreset] = useState('real') // 'real' | 'blockade' | 'surge' | 'heavy'
  const [customFlow, setCustomFlow] = useState(null)
  const [customHeavyPct, setCustomHeavyPct] = useState(null)

  const [analysis, setAnalysis] = useState(null)
  const [tollHistory, setTollHistory] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)
  const [monitoring, setMonitoring] = useState(null)
  const [health, setHealth] = useState(null)

  const [isAnalyzing, setIsAnalyzing] = useState(false)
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

  const runAnalysis = useCallback(
    async (tollName, targetYear, targetMonth, ovFlow = null, ovHeavy = null) => {
      setIsAnalyzing(true)
      setErrorMsg(null)
      try {
        const payload = {
          toll: tollName,
          year: Number(targetYear),
          month: Number(targetMonth),
        }
        if (ovFlow !== null) payload.custom_flow = Number(ovFlow)
        if (ovHeavy !== null) payload.custom_heavy_pct = Number(ovHeavy)

        const [anRes, histRes] = await Promise.all([
          fetch('/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
          }),
          fetch(`/history/${encodeURIComponent(tollName)}`),
        ])

        if (!anRes.ok) {
          const errBody = await anRes.json().catch(() => ({}))
          throw new Error(errBody.detail || `Analysis failed (${anRes.status})`)
        }
        const anData = await anRes.json()
        setAnalysis(anData)

        if (histRes.ok) {
          setTollHistory(await histRes.json())
        }
        fetchMonitoringAndHealth()
      } catch (err) {
        setErrorMsg(err.message)
      } finally {
        setIsAnalyzing(false)
      }
    },
    [fetchMonitoringAndHealth]
  )

  const refreshAllModelState = useCallback(async () => {
    try {
      const [tRes, clRes, infoRes] = await Promise.all([
        fetch('/tolls'),
        fetch('/clusters'),
        fetch('/model-info'),
      ])
      if (tRes.ok) setTolls(await tRes.json())
      if (clRes.ok) setClustersData(await clRes.json())
      if (infoRes.ok) setModelInfo(await infoRes.json())
    } catch (e) {
      console.error('Refresh error:', e)
    }
    await runAnalysis(selectedToll, year, month, customFlow, customHeavyPct)
  }, [runAnalysis, selectedToll, year, month, customFlow, customHeavyPct])

  useEffect(() => {
    async function init() {
      try {
        const [tRes, clRes, infoRes] = await Promise.all([
          fetch('/tolls'),
          fetch('/clusters'),
          fetch('/model-info'),
        ])
        if (tRes.ok) setTolls(await tRes.json())
        if (clRes.ok) setClustersData(await clRes.json())
        if (infoRes.ok) setModelInfo(await infoRes.json())
      } catch (e) {
        console.error('Initialization error:', e)
      }
      await runAnalysis('Camaná', 2026, 3, null, null)
    }
    init()
  }, [runAnalysis])

  const filteredTolls = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q) return tolls
    return tolls.filter(
      (item) =>
        item.name.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.code.toLowerCase().includes(q) ||
        item.cluster_name.toLowerCase().includes(q) ||
        item.cluster_name_es.toLowerCase().includes(q)
    )
  }, [tolls, searchQuery])

  const clearShockAndAnalyze = (nextToll, nextYear, nextMonth) => {
    setShockPreset('real')
    setCustomFlow(null)
    setCustomHeavyPct(null)
    runAnalysis(nextToll, nextYear, nextMonth, null, null)
  }

  const handleSelectToll = (tollName) => {
    setSelectedToll(tollName)
    clearShockAndAnalyze(tollName, year, month)
  }

  const handleSelectYear = (nextYear) => {
    setYear(nextYear)
    clearShockAndAnalyze(selectedToll, nextYear, month)
  }

  const handleSelectMonth = (nextMonth) => {
    setMonth(nextMonth)
    clearShockAndAnalyze(selectedToll, year, nextMonth)
  }

  const handleSelectHistoricalPeriod = (periodStr) => {
    const [yStr, mStr] = periodStr.split('-')
    const y = Number(yStr)
    const m = Number(mStr)
    setYear(y)
    setMonth(m)
    clearShockAndAnalyze(selectedToll, y, m)
  }

  const applyShockPreset = (preset) => {
    setShockPreset(preset)
    const tollRow = tolls.find((item) => item.name === selectedToll || item.code === selectedToll)
    const baseFlow = analysis?.rolling_median_12m || tollRow?.median_flow || 80000
    const baseHeavy = tollRow?.heavy_ratio_pct ?? analysis?.heavy_share_pct ?? 38

    if (preset === 'real') {
      setCustomFlow(null)
      setCustomHeavyPct(null)
      runAnalysis(selectedToll, year, month, null, null)
    } else if (preset === 'blockade') {
      const f = Math.round(baseFlow * 0.25)
      setCustomFlow(f)
      setCustomHeavyPct(Math.min(90, Number((baseHeavy + 15).toFixed(1))))
      runAnalysis(selectedToll, year, month, f, Math.min(90, baseHeavy + 15))
    } else if (preset === 'surge') {
      const f = Math.round(baseFlow * 2.2)
      setCustomFlow(f)
      setCustomHeavyPct(Math.max(10, Number((baseHeavy - 12).toFixed(1))))
      runAnalysis(selectedToll, year, month, f, Math.max(10, baseHeavy - 12))
    } else if (preset === 'heavy') {
      const h = Math.min(95, Number((baseHeavy + 32).toFixed(1)))
      setCustomFlow(baseFlow)
      setCustomHeavyPct(h)
      runAnalysis(selectedToll, year, month, baseFlow, h)
    }
  }

  const chartData = useMemo(() => {
    if (!tollHistory?.points) return []
    return historyWindow > 0 ? tollHistory.points.slice(-historyWindow) : tollHistory.points
  }, [tollHistory, historyWindow])

  const pcaSeriesByCluster = useMemo(() => {
    if (!clustersData?.points || !clustersData?.clusters) return []
    return clustersData.clusters.map((cl) => ({
      ...cl,
      label: lang === 'es' ? cl.name_es : cl.name_en,
      points: clustersData.points
        .filter((p) => p.cluster_id === cl.cluster_id && p.name !== selectedToll)
        .map((p) => ({ ...p, z: p.median_flow })),
    }))
  }, [clustersData, lang, selectedToll])

  const selectedPcaPoint = useMemo(() => {
    if (!clustersData?.points) return []
    const match = clustersData.points.find((p) => p.name === selectedToll || p.code === selectedToll)
    return match ? [{ ...match, z: match.median_flow * 1.8 }] : []
  }, [clustersData, selectedToll])

  const clusterDisplayName =
    lang === 'es' ? analysis?.cluster?.cluster_name_es : analysis?.cluster?.cluster_name

  return (
    <>
      <div className="bg-grid" />
      <div className="app-shell">
        {/* Liquid Glass Topbar */}
        <header className="topbar">
          <div className="brand">
            <div className="brand-icon">
              <Navigation size={22} />
            </div>
            <div>
              <div className="brand-title">
                <span>Toll Flow Peru</span>
                <span className="brand-badge">MLOps Unit 2 · Unsupervised</span>
              </div>
              <div className="brand-sub">{t.brandSubtitle}</div>
            </div>
          </div>

          <SegmentedControl
            id="main-nav"
            ariaLabel="Primary navigation"
            value={activeTab}
            onChange={setActiveTab}
            options={[
              { value: 'predict', label: t.tabs.predict, icon: Compass },
              { value: 'model', label: t.tabs.model, icon: Cpu },
              { value: 'monitoring', label: t.tabs.monitoring, icon: Activity },
              { value: 'data', label: t.tabs.data, icon: Database },
            ]}
          />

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
                {modelInfo?.version || 'UnsupervisedBundle'}
              </span>
            </div>
          </div>
        </header>

        {/* Tab 1: Unsupervised Cluster & Anomaly Explorer */}
        {activeTab === 'predict' && (
          <div className="predict-layout">
            {/* Left Control Sidebar */}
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

              {/* Cluster Representative Chips */}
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

              {/* Searchable 73 Toll Plant Catalog */}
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
                          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                            <span>{item.name}</span>
                            <span
                              style={{
                                fontSize: '0.64rem',
                                padding: '1px 6px',
                                borderRadius: 999,
                                background: '#ffffff',
                                border: `1px solid ${item.cluster_color}`,
                                color: item.cluster_color,
                                fontWeight: 700,
                              }}
                            >
                              C{item.cluster_id}
                            </span>
                          </div>
                          <div style={{ fontSize: '0.72rem', color: '#386b68', fontWeight: 500 }}>
                            {item.department} · {item.heavy_ratio_pct}% heavy
                          </div>
                        </div>
                        <div className="toll-option-meta">
                          {(item.last_flow / 1000).toFixed(1)}k
                        </div>
                      </SpringButton>
                    )
                  })}
                </div>
              </div>

              {/* Target Year Segmented Control (includes 2020 COVID & 2023 disruptions) */}
              <div className="field-group">
                <div className="field-label">
                  <span>{t.targetYear}</span>
                  <span style={{ fontSize: '0.72rem', color: '#0d847d' }}>
                    {shockPreset === 'real' ? t.historicalMode : t.simulationMode}
                  </span>
                </div>
                <div style={{ display: 'flex' }}>
                  <SegmentedControl
                    id="year-seg"
                    ariaLabel={t.targetYear}
                    value={year}
                    onChange={handleSelectYear}
                    options={[
                      { value: 2020, label: '2020' },
                      { value: 2023, label: '2023' },
                      { value: 2025, label: '2025' },
                      { value: 2026, label: '2026' },
                    ]}
                  />
                </div>
              </div>

              {/* Target Month Grid */}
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

              {/* What-If Anomaly Simulator Presets */}
              <div className="field-group">
                <div className="field-label">
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Sliders size={13} color="#0d847d" />
                    {t.shockPresetsLabel}
                  </span>
                </div>
                <div className="quick-chips">
                  {[
                    { key: 'real', label: t.presetHistorical },
                    { key: 'blockade', label: t.presetBlockade },
                    { key: 'surge', label: t.presetSurge },
                    { key: 'heavy', label: t.presetHeavyShift },
                  ].map((p) => (
                    <SpringButton
                      key={p.key}
                      className={`chip ${shockPreset === p.key ? 'active' : ''}`}
                      onClick={() => applyShockPreset(p.key)}
                    >
                      {p.label}
                    </SpringButton>
                  ))}
                </div>
              </div>

              <SpringButton
                className="predict-btn"
                disabled={isAnalyzing}
                scaleTap={0.96}
                scaleHover={1.015}
                onClick={() => runAnalysis(selectedToll, year, month, customFlow, customHeavyPct)}
              >
                {isAnalyzing ? <RefreshCw size={18} /> : <Sparkles size={18} />}
                <span>{isAnalyzing ? t.analyzingBtn : t.analyzeBtn}</span>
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
              {/* 4 Unsupervised KPI Cards */}
              <div className="kpi-grid">
                <div className="kpi-card" style={{ borderColor: analysis?.cluster?.color || '#5cd6ce' }}>
                  <div className="kpi-label">
                    <span>{t.kpiCluster}</span>
                    <Compass size={15} color={analysis?.cluster?.color || '#0d847d'} />
                  </div>
                  <div
                    style={{
                      fontSize: '1.03rem',
                      fontWeight: 800,
                      color: '#072a28',
                      marginTop: 8,
                      lineHeight: 1.25,
                    }}
                  >
                    {clusterDisplayName ? `C${analysis?.cluster?.cluster_id} · ${clusterDisplayName}` : '—'}
                  </div>
                  <div className="kpi-foot">
                    <span>
                      {t.kpiClusterDist
                        .replace('{d}', analysis?.cluster?.centroid_distance ?? '—')
                        .replace('{med}', (analysis?.cluster?.cluster_median_flow || 0).toLocaleString())}
                    </span>
                  </div>
                </div>

                <div
                  className="kpi-card"
                  style={{
                    borderColor: analysis?.is_anomaly ? '#fb7185' : '#5cd6ce',
                    background: analysis?.is_anomaly ? '#fff1f2' : undefined,
                  }}
                >
                  <div className="kpi-label">
                    <span>{t.kpiAnomalyScore}</span>
                    {analysis?.is_anomaly ? (
                      <ShieldAlert size={16} color="#be123c" />
                    ) : (
                      <ShieldCheck size={16} color="#0d9488" />
                    )}
                  </div>
                  <div
                    className="kpi-value"
                    style={{ color: analysis?.is_anomaly ? '#be123c' : '#0d847d' }}
                  >
                    <AnimatedNumber value={analysis?.anomaly_score || 0} decimals={1} suffix=" / 100" />
                  </div>
                  <div className="kpi-foot">
                    <span
                      className={
                        analysis?.is_anomaly
                          ? 'badge-down'
                          : analysis?.anomaly_status === 'watch'
                          ? 'badge-warn'
                          : 'badge-up'
                      }
                    >
                      {analysis?.is_anomaly
                        ? t.kpiStatusAnomaly
                        : analysis?.anomaly_status === 'watch'
                        ? t.kpiStatusWatch
                        : t.kpiStatusNormal}
                    </span>
                    <span className="mono" style={{ fontSize: '0.72rem' }}>
                      {t.kpiDriverLabel.replace('{driver}', analysis?.primary_driver || '—')}
                    </span>
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">
                    <span>{t.kpiEvaluatedFlow} ({analysis?.period || `${year}-${String(month).padStart(2, '0')}`})</span>
                    <BarChart3 size={15} color="#0d847d" />
                  </div>
                  <div className="kpi-value" style={{ color: '#084c48' }}>
                    <AnimatedNumber value={analysis?.evaluated_flow || 0} />
                  </div>
                  <div className="kpi-foot">
                    <span className={(analysis?.anomaly?.dev_from_trend_pct || 0) >= 0 ? 'badge-up' : 'badge-down'}>
                      {(analysis?.anomaly?.dev_from_trend_pct || 0) >= 0
                        ? `+${analysis?.anomaly?.dev_from_trend_pct}%`
                        : `${analysis?.anomaly?.dev_from_trend_pct}%`}
                    </span>
                    <span>
                      {t.kpiDevTrend.replace('{pct}', analysis?.anomaly?.dev_from_trend_pct ?? 0)}
                    </span>
                  </div>
                </div>

                <div className="kpi-card">
                  <div className="kpi-label">
                    <span>{t.kpiHeavyMix}</span>
                    <Truck size={15} color="#b45309" />
                  </div>
                  <div className="kpi-value" style={{ color: '#072a28' }}>
                    <AnimatedNumber value={analysis?.heavy_share_pct || 0} decimals={1} suffix="%" />
                  </div>
                  <div className="kpi-foot">
                    <span>
                      {t.kpiHeavyDetail
                        .replace('{heavy}', (analysis?.heavy_flow || 0).toLocaleString())
                        .replace('{light}', (analysis?.light_flow || 0).toLocaleString())}
                    </span>
                  </div>
                </div>
              </div>

              {/* Animated Highway Telemetry Stage */}
              <HighwayTollVisualizer analysis={analysis} isAnalyzing={isAnalyzing} lang={lang} t={t} />

              {/* Row 1: 2D PCA Cluster Map + Top 5 Peer Tolls */}
              <div className="grid-2" style={{ marginBottom: 18 }}>
                <div className="card">
                  <div className="card-header">
                    <div>
                      <div className="card-title">
                        <Compass size={18} color="#0d847d" />
                        <span>{t.pcaMapTitle}</span>
                      </div>
                      <div className="card-subtitle">{t.pcaMapSub}</div>
                    </div>
                  </div>

                  <div style={{ height: 295 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 16, left: 4, bottom: 16 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                        <XAxis
                          type="number"
                          dataKey="pc1"
                          name="PC1"
                          tick={{ fill: '#386b68', fontSize: 11 }}
                          label={{ value: 'PC1 (Volume + Freight Intensity)', position: 'bottom', offset: 0, fontSize: 11, fill: '#386b68' }}
                        />
                        <YAxis
                          type="number"
                          dataKey="pc2"
                          name="PC2"
                          tick={{ fill: '#386b68', fontSize: 11 }}
                          label={{ value: 'PC2 (Seasonality / Volatility)', angle: -90, position: 'insideLeft', fontSize: 11, fill: '#386b68' }}
                        />
                        <ZAxis type="number" dataKey="z" range={[50, 260]} />
                        <Tooltip
                          cursor={{ strokeDasharray: '3 3' }}
                          content={({ active, payload }) => {
                            if (!active || !payload?.length) return null
                            const d = payload[0].payload
                            return (
                              <div
                                style={{
                                  background: '#faffff',
                                  border: `1.5px solid ${d.color || '#0d847d'}`,
                                  borderRadius: 10,
                                  padding: '8px 12px',
                                  fontSize: '0.78rem',
                                  color: '#072a28',
                                  boxShadow: '0 6px 18px rgba(7,42,40,0.12)',
                                }}
                              >
                                <div style={{ fontWeight: 800, color: d.color || '#0d847d' }}>
                                  {d.name} ({d.code})
                                </div>
                                <div>{lang === 'es' ? d.cluster_name_es : d.cluster_name}</div>
                                <div className="mono">
                                  Median: {d.median_flow?.toLocaleString()} veh · Heavy: {d.heavy_ratio_pct}%
                                </div>
                                <div className="mono" style={{ fontSize: '0.72rem', color: '#386b68' }}>
                                  PC1: {d.pc1} · PC2: {d.pc2}
                                </div>
                              </div>
                            )
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        {pcaSeriesByCluster.map((series) => (
                          <Scatter
                            key={series.cluster_id}
                            name={`C${series.cluster_id}: ${series.label}`}
                            data={series.points}
                            fill={series.color}
                            fillOpacity={0.78}
                            onClick={(pt) => pt?.name && handleSelectToll(pt.name)}
                            style={{ cursor: 'pointer' }}
                          />
                        ))}
                        {selectedPcaPoint.length > 0 && (
                          <Scatter
                            name={`★ ${selectedToll}`}
                            data={selectedPcaPoint}
                            fill="#be123c"
                            stroke="#ffffff"
                            strokeWidth={2}
                          />
                        )}
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="card">
                  <div className="card-header">
                    <div>
                      <div className="card-title">
                        <Layers size={18} color="#0d847d" />
                        <span>{t.peersTitle}</span>
                      </div>
                      <div className="card-subtitle">{t.peersSub}</div>
                    </div>
                  </div>
                  <div style={{ maxHeight: 295, overflowY: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Toll Plant</th>
                          <th>Cluster</th>
                          <th>PCA Dist.</th>
                          <th>Median Flow</th>
                          <th>Heavy %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(analysis?.peer_tolls || []).map((peer) => (
                          <tr
                            key={peer.code}
                            onClick={() => handleSelectToll(peer.name)}
                            style={{ cursor: 'pointer' }}
                          >
                            <td style={{ fontWeight: 700, color: '#0d847d' }}>
                              {peer.name}
                              <div style={{ fontSize: '0.7rem', color: '#386b68', fontWeight: 500 }}>
                                {peer.department}
                              </div>
                            </td>
                            <td>
                              <span
                                className="cluster-pill"
                                style={{ color: peer.color, borderColor: peer.color, background: '#ecf9f8' }}
                              >
                                C{peer.cluster_id}
                              </span>
                            </td>
                            <td className="mono">{peer.distance.toFixed(3)}</td>
                            <td className="mono">{peer.median_flow.toLocaleString()}</td>
                            <td className="mono">{peer.heavy_ratio_pct}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {/* Row 2: Historical Flow + Detected Anomalies Chart & Table */}
              <div className="card">
                <div className="card-header" style={{ flexWrap: 'wrap' }}>
                  <div>
                    <div className="card-title">
                      <BarChart3 size={18} color="#0d847d" />
                      <span>
                        {t.chartTitle} — {analysis?.toll_name || selectedToll} ({analysis?.toll_code})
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
                      { value: 36, label: '36M' },
                      { value: 72, label: '72M' },
                      { value: 0, label: t.rangeAll },
                    ]}
                  />
                </div>

                <div style={{ height: 300 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={chartData} margin={{ top: 12, right: 20, left: 8, bottom: 10 }}>
                      <defs>
                        <linearGradient id="histGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#2bb5ad" stopOpacity={0.36} />
                          <stop offset="95%" stopColor="#2bb5ad" stopOpacity={0.03} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(13,132,125,0.14)" />
                      <XAxis dataKey="period" tick={{ fill: '#386b68', fontSize: 11 }} minTickGap={26} />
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
                        }}
                        formatter={(val, name) => [
                          Number(val).toLocaleString() + ` ${t.vehiclesUnit}`,
                          name,
                        ]}
                      />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <ReferenceLine
                        x={analysis?.period}
                        stroke="#0d847d"
                        strokeDasharray="4 4"
                      />
                      <Area
                        type="monotone"
                        dataKey="flow"
                        name={t.histFlowName}
                        stroke="#14a39b"
                        strokeWidth={2.1}
                        fill="url(#histGrad)"
                        animationDuration={500}
                      />
                      <Line
                        type="monotone"
                        dataKey="rolling_median"
                        name={t.rollMedName}
                        stroke="#072a28"
                        strokeWidth={1.8}
                        strokeDasharray="5 4"
                        dot={false}
                      />
                      <Scatter
                        dataKey="anomaly_flow"
                        name={t.anomalyMarkerName}
                        fill="#e11d48"
                        shape="circle"
                      />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>

                {/* Clickable Detected Historical Anomalies Table */}
                <div style={{ marginTop: 18 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <div>
                      <div style={{ fontWeight: 800, fontSize: '0.9rem', color: '#072a28' }}>
                        {t.detectedAnomaliesTitle} ({tollHistory?.anomalies?.length || 0})
                      </div>
                      <div style={{ fontSize: '0.76rem', color: '#386b68' }}>
                        {t.detectedAnomaliesSub}
                      </div>
                    </div>
                  </div>
                  {tollHistory?.anomalies?.length > 0 ? (
                    <div style={{ maxHeight: 190, overflowY: 'auto' }}>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>{t.colPeriod}</th>
                            <th>{t.colFlow}</th>
                            <th>12M Med.</th>
                            <th>{t.colYoy}</th>
                            <th>{t.colScore}</th>
                            <th>{t.colDriver}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {tollHistory.anomalies.map((an) => (
                            <tr
                              key={an.period}
                              className={an.period === analysis?.period ? 'highlight-row' : ''}
                              onClick={() => handleSelectHistoricalPeriod(an.period)}
                              style={{ cursor: 'pointer' }}
                            >
                              <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>
                                {an.period}
                              </td>
                              <td className="mono">{an.flow.toLocaleString()}</td>
                              <td className="mono">{an.rolling_median.toLocaleString()}</td>
                              <td>
                                <span className={an.yoy_pct >= 0 ? 'badge-up' : 'badge-down'}>
                                  {an.yoy_pct >= 0 ? `+${an.yoy_pct}%` : `${an.yoy_pct}%`}
                                </span>
                              </td>
                              <td>
                                <span className="badge-down">{an.anomaly_score} / 100</span>
                              </td>
                              <td className="mono" style={{ fontSize: '0.75rem' }}>
                                {an.primary_driver}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div style={{ fontSize: '0.8rem', color: '#386b68', padding: '6px 0' }}>
                      {t.noAnomaliesForToll}
                    </div>
                  )}
                </div>
              </div>

              {/* Dual Unsupervised Feature Vector Animator */}
              <FeaturePipelineAnimator analysis={analysis} t={t} />
            </div>
          </div>
        )}

        {/* Tab 2: Unsupervised Model Info */}
        {activeTab === 'model' && <ModelInfoTab modelInfo={modelInfo} lang={lang} t={t} />}

        {/* Tab 3: Unsupervised Monitoring & Drift */}
        {activeTab === 'monitoring' && (
          <MonitoringTab
            monitoring={monitoring}
            health={health}
            onRefresh={fetchMonitoringAndHealth}
            isRefreshing={isRefreshingMon}
            t={t}
          />
        )}

        {/* Tab 4: Direct Web Data Ingestion & Live Retraining */}
        {activeTab === 'data' && (
          <DataMaintenanceTab tolls={tolls} onModelUpdated={refreshAllModelState} t={t} />
        )}
      </div>
    </>
  )
}

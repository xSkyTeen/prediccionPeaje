import React, { useState, useEffect, useCallback, useRef } from 'react'
import {
  UploadCloud,
  CheckCircle2,
  AlertTriangle,
  Database,
  RefreshCw,
  Download,
  Sparkles,
  FileSpreadsheet,
  Calendar,
  ShieldCheck,
  RotateCcw,
  PlusCircle,
  Layers,
} from 'lucide-react'
import { SpringButton, SegmentedControl } from './SpringControl'

export default function DataMaintenanceTab({ tolls, onModelUpdated, t }) {
  const dt = t?.dataTab || {}
  const fileInputRef = useRef(null)

  const [mode, setMode] = useState('csv') // 'csv' | 'batch' | 'single'
  const [statusData, setStatusData] = useState(null)
  const [csvText, setCsvText] = useState('')
  const [fileName, setFileName] = useState('')
  const [growthPct, setGrowthPct] = useState(3.5)
  const [injectAnoms, setInjectAnoms] = useState(0)

  const [singleTollCode, setSingleTollCode] = useState('04PE1SCAM1')
  const [singleYear, setSingleYear] = useState(2026)
  const [singleMonth, setSingleMonth] = useState(4)
  const [singleFlow, setSingleFlow] = useState(76500)

  const [isBusy, setIsBusy] = useState(false)
  const [isResetting, setIsResetting] = useState(false)
  const [validationResult, setValidationResult] = useState(null)
  const [retrainResult, setRetrainResult] = useState(null)
  const [errorBox, setErrorBox] = useState(null)

  const fetchStatus = useCallback(async () => {
    try {
      const res = await fetch('/data/status')
      if (res.ok) {
        const data = await res.json()
        setStatusData(data)
        if (data?.split?.max_period) {
          const [yStr, mStr] = data.split.max_period.split('-')
          let y = Number(yStr)
          let m = Number(mStr) + 1
          if (m > 12) {
            m = 1
            y += 1
          }
          setSingleYear(y)
          setSingleMonth(m)
        }
      }
    } catch (err) {
      console.error('Error loading /data/status:', err)
    }
  }, [])

  useEffect(() => {
    fetchStatus()
  }, [fetchStatus])

  const handleFileChange = (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setFileName(file.name)
    setErrorBox(null)
    const reader = new FileReader()
    reader.onload = (ev) => setCsvText(String(ev.target?.result || ''))
    reader.readAsText(file)
  }

  const handleLoadSampleCsv = async () => {
    setErrorBox(null)
    try {
      const res = await fetch('/data/template-csv')
      if (res.ok) {
        const text = await res.text()
        setCsvText(text)
        setFileName('peajes_next_month_template.csv')
      }
    } catch (err) {
      setErrorBox({ message: err.message, errors: [] })
    }
  }

  const handleValidateCsvOnly = async () => {
    if (!csvText.trim()) {
      setErrorBox({ message: 'CSV content is empty. Select a file or load the sample template first.', errors: [] })
      return
    }
    setIsBusy(true)
    setErrorBox(null)
    try {
      const res = await fetch('/data/validate-csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_content: csvText, retrain: false }),
      })
      const body = await res.json()
      if (!res.ok) {
        const detail = body.detail || {}
        throw {
          message: typeof detail === 'string' ? detail : detail.message || 'Validation failed',
          errors: detail.errors || [],
        }
      }
      setValidationResult(body)
    } catch (err) {
      setValidationResult(null)
      setErrorBox({ message: err.message || 'Validation failed', errors: err.errors || [] })
    } finally {
      setIsBusy(false)
    }
  }

  const handleUploadCsvAndRetrain = async () => {
    if (!csvText.trim()) {
      setErrorBox({ message: 'CSV content is empty. Select a file or load the sample template first.', errors: [] })
      return
    }
    setIsBusy(true)
    setErrorBox(null)
    try {
      const res = await fetch('/data/upload-csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_content: csvText, retrain: true }),
      })
      const body = await res.json()
      if (!res.ok) {
        const detail = body.detail || {}
        throw {
          message: typeof detail === 'string' ? detail : detail.message || 'Upload failed',
          errors: detail.errors || [],
        }
      }
      setValidationResult({ valid: true, validation: body.validation, preview: [] })
      setRetrainResult(body)
      await fetchStatus()
      if (onModelUpdated) await onModelUpdated()
    } catch (err) {
      setErrorBox({ message: err.message || 'Upload failed', errors: err.errors || [] })
    } finally {
      setIsBusy(false)
    }
  }

  const handleAppendNextMonthBatch = async () => {
    setIsBusy(true)
    setErrorBox(null)
    try {
      const res = await fetch('/data/append-records', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          simulate_next_month: true,
          growth_pct: Number(growthPct),
          inject_anomalies: Number(injectAnoms),
          retrain: true,
        }),
      })
      const body = await res.json()
      if (!res.ok) {
        const detail = body.detail || {}
        throw {
          message: typeof detail === 'string' ? detail : detail.message || 'Batch ingestion failed',
          errors: detail.errors || [],
        }
      }
      setValidationResult({ valid: true, validation: body.validation, preview: [] })
      setRetrainResult(body)
      await fetchStatus()
      if (onModelUpdated) await onModelUpdated()
    } catch (err) {
      setErrorBox({ message: err.message || 'Batch ingestion failed', errors: err.errors || [] })
    } finally {
      setIsBusy(false)
    }
  }

  const handleSingleRecordSubmit = async (e) => {
    e.preventDefault()
    setIsBusy(true)
    setErrorBox(null)
    const tollObj = tolls.find((item) => item.code === singleTollCode || item.name === singleTollCode) || {
      code: '04PE1SCAM1',
      name: 'Camaná',
      department: 'Arequipa',
      operator: 'Concesionado',
    }
    try {
      const res = await fetch('/data/append-records', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          records: [
            {
              CODIGO_PEAJE: tollObj.code,
              NOMBRE_PEAJE: tollObj.name,
              DEPARTAMENTO: tollObj.department,
              ADMINIST: tollObj.operator,
              ANIO: Number(singleYear),
              MES: Number(singleMonth),
              VEH_TOTAL: Number(singleFlow),
            },
          ],
          simulate_next_month: false,
          retrain: true,
        }),
      })
      const body = await res.json()
      if (!res.ok) {
        const detail = body.detail || {}
        throw {
          message: typeof detail === 'string' ? detail : detail.message || 'Record validation failed',
          errors: detail.errors || [],
        }
      }
      setValidationResult({ valid: true, validation: body.validation, preview: [] })
      setRetrainResult(body)
      await fetchStatus()
      if (onModelUpdated) await onModelUpdated()
    } catch (err) {
      setErrorBox({ message: err.message || 'Validation failed', errors: err.errors || [] })
    } finally {
      setIsBusy(false)
    }
  }

  const handleResetDataset = async () => {
    setIsResetting(true)
    setErrorBox(null)
    try {
      const res = await fetch('/data/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ max_period: '2026-03' }),
      })
      const body = await res.json()
      if (!res.ok) {
        const detail = body.detail || {}
        throw {
          message: typeof detail === 'string' ? detail : detail.message || 'Reset failed',
          errors: detail.errors || [],
        }
      }
      setRetrainResult(body)
      setValidationResult(null)
      await fetchStatus()
      if (onModelUpdated) await onModelUpdated()
    } catch (err) {
      setErrorBox({ message: err.message || 'Reset failed', errors: err.errors || [] })
    } finally {
      setIsResetting(false)
    }
  }

  const sp = statusData?.split

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Top Banner */}
      <div className="card card-glow-cyan">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 14,
          }}
        >
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <span className="badge-up" style={{ fontSize: '0.72rem', padding: '3px 10px' }}>
                {dt.badge}
              </span>
              <span
                className="mono"
                style={{
                  fontSize: '0.75rem',
                  color: '#084c48',
                  background: '#c4f3ee',
                  padding: '2px 9px',
                  borderRadius: 999,
                  fontWeight: 700,
                }}
              >
                {statusData?.model_version || 'UnsupervisedBundle'}
              </span>
            </div>
            <h2 style={{ fontSize: '1.22rem', fontWeight: 800, color: '#072a28' }}>{dt.title}</h2>
            <p style={{ fontSize: '0.84rem', color: '#386b68', marginTop: 3, maxWidth: 880 }}>
              {dt.sub}
            </p>
          </div>

          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <a href="/data/template-csv" download style={{ textDecoration: 'none' }}>
              <SpringButton
                type="button"
                className="chip active"
                style={{ display: 'inline-flex', alignItems: 'center', gap: 7, padding: '9px 14px', fontSize: '0.8rem' }}
              >
                <Download size={15} />
                <span>{dt.downloadTemplateBtn}</span>
              </SpringButton>
            </a>

            <SpringButton
              type="button"
              className="chip"
              disabled={isResetting || isBusy}
              onClick={handleResetDataset}
              style={{ display: 'inline-flex', alignItems: 'center', gap: 7, padding: '9px 14px', fontSize: '0.8rem' }}
            >
              <RotateCcw size={15} />
              <span>{isResetting ? dt.resettingBtn : dt.resetBtn}</span>
            </SpringButton>
          </div>
        </div>

        {/* 12M Rolling Evaluation Window Bar */}
        {sp && (
          <div
            style={{
              marginTop: 16,
              padding: '14px 16px',
              borderRadius: 14,
              background: '#ecf9f8',
              border: '1px solid #99e6df',
            }}
          >
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 8,
                marginBottom: 10,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Calendar size={16} color="#0d847d" />
                <span style={{ fontWeight: 800, fontSize: '0.86rem', color: '#072a28' }}>
                  {dt.splitBannerTitle}
                </span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <span className="mono" style={{ fontSize: '0.76rem', color: '#1e4e4b', fontWeight: 700 }}>
                  Total: {sp.total_consolidated_rows?.toLocaleString()} {dt.rowsWord} · {sp.active_tolls_in_last_period}{' '}
                  {dt.activeTollsWord}
                </span>
                <span className="badge-up">
                  ✓ {sp.eval_months_count} / 12 Months Eval ({sp.eval_from} → {sp.eval_to})
                </span>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '3.2fr 1.2fr', gap: 8, alignItems: 'stretch' }}>
              <div
                style={{
                  background: '#d7f2ef',
                  border: '1px solid #6fd4cb',
                  borderRadius: 11,
                  padding: '10px 14px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 6,
                }}
              >
                <div>
                  <div style={{ fontSize: '0.72rem', fontWeight: 800, color: '#084c48', textTransform: 'uppercase' }}>
                    {dt.trainWindowLabel}
                  </div>
                  <div className="mono" style={{ fontSize: '0.92rem', fontWeight: 800, color: '#072a28', marginTop: 2 }}>
                    {sp.baseline_from} → {sp.baseline_to}
                  </div>
                </div>
                <div className="mono" style={{ fontSize: '0.82rem', fontWeight: 700, color: '#0d847d' }}>
                  {sp.baseline_rows?.toLocaleString()} {dt.rowsWord}
                </div>
              </div>

              <div
                style={{
                  background: 'linear-gradient(135deg, #0d847d 0%, #14a39b 100%)',
                  color: '#ffffff',
                  borderRadius: 11,
                  padding: '10px 14px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 6,
                  boxShadow: '0 4px 14px rgba(13, 132, 125, 0.25)',
                }}
              >
                <div>
                  <div style={{ fontSize: '0.7rem', fontWeight: 800, opacity: 0.92, textTransform: 'uppercase' }}>
                    {dt.testWindowLabel}
                  </div>
                  <div className="mono" style={{ fontSize: '0.92rem', fontWeight: 800, marginTop: 2 }}>
                    {sp.eval_from} → {sp.eval_to}
                  </div>
                </div>
                <span
                  className="mono"
                  style={{
                    background: 'rgba(255,255,255,0.22)',
                    padding: '2px 8px',
                    borderRadius: 999,
                    fontSize: '0.72rem',
                    fontWeight: 800,
                  }}
                >
                  {sp.eval_months_count}M · {sp.eval_rows} {dt.rowsWord}
                </span>
              </div>
            </div>
            <div style={{ fontSize: '0.76rem', color: '#386b68', marginTop: 7 }}>{dt.splitBannerSub}</div>
          </div>
        )}
      </div>

      {/* Main Two Columns */}
      <div className="grid-2" style={{ alignItems: 'start' }}>
        <div className="card">
          <div className="card-header" style={{ flexWrap: 'wrap' }}>
            <div className="card-title">
              <UploadCloud size={18} color="#0d847d" />
              <span>Dataset Ingestion</span>
            </div>

            <SegmentedControl
              id="ingest-mode-seg"
              size="sm"
              ariaLabel="Data ingestion mode"
              value={mode}
              onChange={(m) => {
                setMode(m)
                setErrorBox(null)
              }}
              options={[
                { value: 'csv', label: dt.modeCsv, icon: FileSpreadsheet },
                { value: 'batch', label: dt.modeBatch, icon: Layers },
                { value: 'single', label: dt.modeSingle, icon: PlusCircle },
              ]}
            />
          </div>

          {mode === 'csv' && (
            <div>
              <div
                onClick={() => fileInputRef.current?.click()}
                style={{
                  border: '2px dashed #5cd6ce',
                  borderRadius: 14,
                  background: '#ecf9f8',
                  padding: '20px 16px',
                  textAlign: 'center',
                  cursor: 'pointer',
                  marginBottom: 12,
                }}
              >
                <input ref={fileInputRef} type="file" accept=".csv,.txt" onChange={handleFileChange} style={{ display: 'none' }} />
                <UploadCloud size={28} color="#0d847d" style={{ marginBottom: 6 }} />
                <div style={{ fontWeight: 700, fontSize: '0.9rem', color: '#072a28' }}>
                  {fileName ? `📄 ${fileName}` : dt.dropzoneTitle}
                </div>
                <div style={{ fontSize: '0.76rem', color: '#386b68', marginTop: 4 }}>{dt.dropzoneSub}</div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                <span style={{ fontSize: '0.75rem', fontWeight: 700, color: '#1e4e4b', textTransform: 'uppercase' }}>
                  CSV Content ({csvText ? `${csvText.trim().split('\n').length} lines` : 'Empty'})
                </span>
                <SpringButton
                  type="button"
                  className="chip"
                  onClick={handleLoadSampleCsv}
                  style={{ fontSize: '0.74rem', padding: '4px 10px', minHeight: 28 }}
                >
                  ⚡ {dt.loadSampleCsvBtn}
                </SpringButton>
              </div>

              <textarea
                className="search-input mono"
                rows={6}
                style={{ fontSize: '0.76rem', lineHeight: 1.45, resize: 'vertical' }}
                placeholder="CODIGO_PEAJE,NOMBRE_PEAJE,DEPARTAMENTO,ADMINIST,ANIO,MES,VEH_TOTAL&#10;04PE1SCAM1,Camaná,Arequipa,Concesionado,2026,4,76850"
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
              />

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.6fr', gap: 10, marginTop: 12 }}>
                <SpringButton
                  type="button"
                  className="chip"
                  disabled={isBusy}
                  onClick={handleValidateCsvOnly}
                  style={{ minHeight: 46, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, fontWeight: 700, fontSize: '0.85rem' }}
                >
                  <ShieldCheck size={17} color="#0d847d" />
                  <span>{dt.validateOnlyBtn}</span>
                </SpringButton>

                <SpringButton
                  type="button"
                  className="predict-btn"
                  disabled={isBusy}
                  onClick={handleUploadCsvAndRetrain}
                  style={{ marginTop: 0, minHeight: 46 }}
                >
                  {isBusy ? <RefreshCw size={17} /> : <Sparkles size={17} />}
                  <span>{isBusy ? dt.processingBtn : dt.uploadAndRetrainBtn}</span>
                </SpringButton>
              </div>
            </div>
          )}

          {mode === 'batch' && (
            <div style={{ background: '#ecf9f8', border: '1px solid #b8e5e0', borderRadius: 14, padding: 16 }}>
              <div style={{ fontWeight: 800, fontSize: '0.95rem', color: '#072a28' }}>{dt.batchTitle}</div>
              <p style={{ fontSize: '0.81rem', color: '#386b68', marginTop: 4, lineHeight: 1.45 }}>{dt.batchSub}</p>

              <div className="field-group" style={{ marginTop: 14 }}>
                <div className="field-label">
                  <span>{dt.growthLabel}</span>
                  <span className="mono" style={{ color: '#0d847d', fontWeight: 800 }}>
                    {growthPct >= 0 ? `+${growthPct}%` : `${growthPct}%`}
                  </span>
                </div>
                <div className="quick-chips">
                  {[-2.0, 0.0, 2.0, 3.5, 5.0, 8.0].map((val) => (
                    <SpringButton
                      key={val}
                      type="button"
                      className={`chip ${Number(growthPct) === val ? 'active' : ''}`}
                      onClick={() => setGrowthPct(val)}
                    >
                      {val >= 0 ? `+${val.toFixed(1)}%` : `${val.toFixed(1)}%`} YoY
                    </SpringButton>
                  ))}
                </div>
              </div>

              <div className="field-group" style={{ marginTop: 10 }}>
                <div className="field-label">
                  <span>{dt.injectAnomLabel}</span>
                  <span className="mono" style={{ color: injectAnoms > 0 ? '#be123c' : '#0d847d', fontWeight: 800 }}>
                    {injectAnoms} tolls (-78%)
                  </span>
                </div>
                <div className="quick-chips">
                  {[0, 3, 6].map((cnt) => (
                    <SpringButton
                      key={cnt}
                      type="button"
                      className={`chip ${injectAnoms === cnt ? 'active' : ''}`}
                      onClick={() => setInjectAnoms(cnt)}
                    >
                      {cnt === 0 ? '0 (Normal Month)' : `${cnt} Blockade Shocks`}
                    </SpringButton>
                  ))}
                </div>
              </div>

              <SpringButton type="button" className="predict-btn" disabled={isBusy} onClick={handleAppendNextMonthBatch}>
                {isBusy ? <RefreshCw size={18} /> : <Sparkles size={18} />}
                <span>{isBusy ? dt.processingBtn : dt.batchBtn}</span>
              </SpringButton>
            </div>
          )}

          {mode === 'single' && (
            <form onSubmit={handleSingleRecordSubmit}>
              <div style={{ fontSize: '0.82rem', color: '#386b68', marginBottom: 12 }}>{dt.singleSub}</div>

              <div className="field-group">
                <div className="field-label">
                  <span>{dt.fieldToll}</span>
                </div>
                <select className="search-input" value={singleTollCode} onChange={(e) => setSingleTollCode(e.target.value)}>
                  {tolls.map((item) => (
                    <option key={item.code} value={item.code}>
                      {item.name} ({item.code}) — {item.department} · {item.operator}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1.3fr', gap: 10 }}>
                <div className="field-group">
                  <div className="field-label"><span>{dt.fieldYear}</span></div>
                  <input type="number" min={2014} max={2035} className="search-input mono" value={singleYear} onChange={(e) => setSingleYear(e.target.value)} required />
                </div>
                <div className="field-group">
                  <div className="field-label"><span>{dt.fieldMonth}</span></div>
                  <input type="number" min={1} max={12} className="search-input mono" value={singleMonth} onChange={(e) => setSingleMonth(e.target.value)} required />
                </div>
                <div className="field-group">
                  <div className="field-label"><span>{dt.fieldFlow}</span></div>
                  <input type="number" min={0} className="search-input mono" value={singleFlow} onChange={(e) => setSingleFlow(e.target.value)} required />
                </div>
              </div>

              <SpringButton type="submit" className="predict-btn" disabled={isBusy}>
                {isBusy ? <RefreshCw size={18} /> : <CheckCircle2 size={18} />}
                <span>{isBusy ? dt.processingBtn : dt.singleBtn}</span>
              </SpringButton>
            </form>
          )}

          {errorBox && (
            <div
              style={{
                marginTop: 14,
                padding: '12px 14px',
                borderRadius: 12,
                background: '#ffe4e6',
                border: '1px solid #fda4af',
                color: '#be123c',
                fontSize: '0.82rem',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 800 }}>
                <AlertTriangle size={16} />
                <span>{errorBox.message}</span>
              </div>
              {errorBox.errors?.length > 0 && (
                <ul style={{ marginTop: 6, paddingLeft: 20, fontSize: '0.78rem' }}>
                  {errorBox.errors.map((errItem, idx) => (
                    <li key={idx}>{errItem}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Right Column */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <ShieldCheck size={18} color="#0d847d" />
                <span>{dt.checklistTitle}</span>
              </div>
              {validationResult?.valid && (
                <span className="badge-up">
                  ✓ {validationResult.validation?.rows_consolidated} {dt.rowsWord} OK
                </span>
              )}
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {[dt.check1, dt.check2, dt.check3, dt.check4, dt.check5].map((label, i) => (
                <div
                  key={i}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 10,
                    padding: '9px 12px',
                    borderRadius: 10,
                    background: '#ecf9f8',
                    border: '1px solid #b8e5e0',
                    fontSize: '0.81rem',
                    color: '#072a28',
                    fontWeight: 600,
                  }}
                >
                  <CheckCircle2 size={16} color="#0d9488" style={{ flexShrink: 0 }} />
                  <span>{label}</span>
                </div>
              ))}
            </div>

            {retrainResult?.retrain && (
              <div
                style={{
                  marginTop: 14,
                  padding: 14,
                  borderRadius: 13,
                  background: '#d1fae5',
                  border: '1px solid #6ee7b7',
                  color: '#065f46',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
                  <span style={{ fontWeight: 800, fontSize: '0.88rem' }}>✅ {dt.resultTitle}</span>
                  <span className="mono" style={{ fontSize: '0.76rem', fontWeight: 700 }}>
                    {retrainResult.elapsed_ms} ms
                  </span>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, fontSize: '0.78rem' }}>
                  <div style={{ background: 'rgba(255,255,255,0.75)', padding: '8px 10px', borderRadius: 9 }}>
                    <div style={{ color: '#047857', fontWeight: 700 }}>{dt.newPeriod}</div>
                    <div className="mono" style={{ fontWeight: 800, fontSize: '0.9rem', color: '#064e3b' }}>
                      {retrainResult.retrain.last_period?.slice(0, 7)}
                    </div>
                  </div>

                  <div style={{ background: 'rgba(255,255,255,0.75)', padding: '8px 10px', borderRadius: 9 }}>
                    <div style={{ color: '#047857', fontWeight: 700 }}>{dt.silAfter}</div>
                    <div className="mono" style={{ fontWeight: 800, fontSize: '0.86rem', color: '#064e3b' }}>
                      {retrainResult.retrain.new_metrics?.silhouette_score?.toFixed(4)} · DB{' '}
                      {retrainResult.retrain.new_metrics?.davies_bouldin_index?.toFixed(3)}
                    </div>
                  </div>

                  <div style={{ background: 'rgba(255,255,255,0.75)', padding: '8px 10px', borderRadius: 9 }}>
                    <div style={{ color: '#047857', fontWeight: 700 }}>{dt.anomRateAfter}</div>
                    <div className="mono" style={{ fontWeight: 800, fontSize: '0.82rem', color: '#064e3b' }}>
                      {retrainResult.retrain.split?.eval_from} → {retrainResult.retrain.split?.eval_to} ·{' '}
                      {retrainResult.retrain.new_metrics?.recent_12m_anomaly_rate_pct}%
                    </div>
                  </div>
                </div>
              </div>
            )}

            {validationResult?.preview?.length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div style={{ fontSize: '0.78rem', fontWeight: 700, color: '#1e4e4b', marginBottom: 6 }}>
                  {dt.previewTitle} ({validationResult.validation?.rows_consolidated} {dt.rowsWord} · Periods:{' '}
                  {validationResult.validation?.periods_in_batch?.join(', ')})
                </div>
                <div style={{ maxHeight: 165, overflowY: 'auto' }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Code</th>
                        <th>Toll</th>
                        <th>Period</th>
                        <th>VEH_TOTAL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {validationResult.preview.map((r, idx) => (
                        <tr key={idx}>
                          <td className="mono">{r.CODIGO_PEAJE}</td>
                          <td>{r.NOMBRE_PEAJE}</td>
                          <td className="mono">{r.FECHA}</td>
                          <td className="mono" style={{ fontWeight: 700, color: '#0d847d' }}>
                            {Number(r.VEH_TOTAL).toLocaleString()}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>

          {/* Audit Log */}
          <div className="card">
            <div className="card-header">
              <div className="card-title">
                <Database size={17} color="#0d847d" />
                <span>{dt.logTitle}</span>
              </div>
            </div>

            {statusData?.ingestion_log?.length > 0 ? (
              <div style={{ maxHeight: 210, overflowY: 'auto' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Rows</th>
                      <th>12M Eval Window</th>
                      <th>Sil / Rate</th>
                      <th>Version</th>
                    </tr>
                  </thead>
                  <tbody>
                    {statusData.ingestion_log.map((entry, idx) => (
                      <tr key={idx} className={idx === 0 ? 'highlight-row' : ''}>
                        <td style={{ fontWeight: 700 }}>{entry.source}</td>
                        <td className="mono">
                          {entry.rows_validated} (+{entry.net_new_rows})
                        </td>
                        <td className="mono" style={{ fontSize: '0.76rem' }}>{entry.eval_window}</td>
                        <td className="mono" style={{ color: '#0d847d', fontWeight: 700 }}>
                          {entry.silhouette} · {entry.anomaly_rate}%
                        </td>
                        <td className="mono" style={{ fontSize: '0.75rem' }}>{entry.model_version}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ fontSize: '0.82rem', color: '#386b68', padding: '8px 2px' }}>{dt.logEmpty}</div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}

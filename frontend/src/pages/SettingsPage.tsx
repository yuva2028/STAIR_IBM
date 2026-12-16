import { useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Cloud,
  Database,
  Lock,
  PlugZap,
  RotateCcw,
  Server,
  Sliders,
  XCircle,
} from 'lucide-react';
import { DemoBadge } from '../components/ui/DemoBadge';
import { GlassCard } from '../components/ui/GlassCard';
import { useSettings } from '../context/SettingsContext';
import { stairApi } from '../services/api';
import type { ApiHealthResponse } from '../types/stair';

const FASTAPI_ENDPOINTS = [
  { method: 'GET', path: '/api/health', desc: 'Backend service & live Colab adapter connection status' },
  { method: 'GET', path: '/api/project/stats', desc: 'KPI counters, model configuration, and architecture stages' },
  { method: 'POST', path: '/api/retrieve', desc: 'Route query through demo, mock backend, uploaded PDF, or live Colab' },
  { method: 'POST', path: '/api/compare', desc: 'Side-by-side STAIR vs. BM25 & Flat 512w Dense RAG baseline' },
  { method: 'GET', path: '/api/sections', desc: 'Load active textbook ToC hierarchy (D2L 1,037 nodes or uploaded PDF)' },
  { method: 'GET', path: '/api/sections/{id}', desc: 'Fetch raw & reconstructed section text by section ID' },
  { method: 'POST', path: '/api/upload-pdf', desc: 'Upload a custom PDF textbook or paper to extract & index cleanly' },
  { method: 'POST', path: '/api/reset-corpus', desc: 'Restore canonical Dive into Deep Learning 1,037-node corpus' },
  { method: 'GET', path: '/api/evaluation', desc: 'Fetch V3, V4 LoRA & V5 Hybrid vs Flat Dense RAG benchmark metrics' },
  { method: 'GET', path: '/api/data-quality', desc: 'Fetch multi-section page audit (105→0 duplicates) & reconstructions' },
];

export function SettingsPage() {
  const { settings, updateSettings, resetSettings } = useSettings();
  const [testing, setTesting] = useState(false);
  const [healthResult, setHealthResult] = useState<ApiHealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const handleTestConnection = async () => {
    setTesting(true);
    setHealthError(null);
    setHealthResult(null);
    try {
      const res = await stairApi.checkHealth(settings);
      setHealthResult(res);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : 'Unable to reach backend endpoint');
    } finally {
      setTesting(false);
    }
  };

  const badgeLabel =
    settings.apiMode === 'server'
      ? 'LIVE SERVER MODE'
      : settings.apiMode === 'live'
      ? 'LIVE COLAB MODE'
      : settings.apiMode === 'mock'
      ? 'MOCK BACKEND MODE'
      : 'DEMO MODE';

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight text-[#F8FAFC] sm:text-3xl">
            Settings
          </h1>
          <p className="mt-1.5 text-sm text-[#94A3B8]">
            Configure operating mode (DEMO, MOCK BACKEND, LIVE COLAB), FastAPI URL, and UI preferences.
          </p>
        </div>

        <button
          type="button"
          onClick={resetSettings}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.05] px-3.5 py-2 text-xs font-semibold text-[#F8FAFC] transition-colors hover:bg-white/[0.1]"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset Defaults
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Operating Mode & FastAPI Connection */}
        <GlassCard className="space-y-5 p-6 lg:col-span-7">
          <div className="flex items-center justify-between border-b border-white/[0.07] pb-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#8B5CF6]/35 bg-[#8B5CF6]/15 text-[#C4B5FD]">
                <Server className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-base font-bold text-[#F8FAFC]">Operating Mode</h2>
                <p className="text-xs text-[#94A3B8]">
                  Use Live Server (self-hosted, zero Colab), browser demo, mock backend, or optional Colab proxy
                </p>
              </div>
            </div>
            <DemoBadge
              label={badgeLabel}
              variant={settings.apiMode === 'live' || settings.apiMode === 'server' ? 'live' : 'demo'}
            />
          </div>

          {/* 4-Mode Selector Cards */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <button
              type="button"
              onClick={() => updateSettings({ apiMode: 'server' })}
              className={`cursor-pointer rounded-xl border p-4 text-left transition-all ${
                settings.apiMode === 'server'
                  ? 'border-emerald-400/60 bg-emerald-500/15 shadow-glow-accent'
                  : 'border-white/[0.08] bg-[#0D1222]/80 hover:border-white/20'
              }`}
            >
              <div className="flex items-center justify-between">
                <Server className="h-4 w-4 text-emerald-300" />
                <span className="font-mono text-[10px] text-emerald-300">Default · Live</span>
              </div>
              <p className="mt-2.5 text-sm font-bold text-[#F8FAFC]">LIVE SERVER</p>
              <p className="mt-1 text-xs text-[#94A3B8]">
                Direct STAIR Hybrid RRF retrieval on Railway/FastAPI — zero Colab dependency.
              </p>
            </button>

            <button
              type="button"
              onClick={() => updateSettings({ apiMode: 'demo' })}
              className={`cursor-pointer rounded-xl border p-4 text-left transition-all ${
                settings.apiMode === 'demo'
                  ? 'border-amber-400/55 bg-amber-400/15'
                  : 'border-white/[0.08] bg-[#0D1222]/80 hover:border-white/20'
              }`}
            >
              <div className="flex items-center justify-between">
                <Database className="h-4 w-4 text-amber-300" />
                <span className="font-mono text-[10px] text-[#94A3B8]">Browser</span>
              </div>
              <p className="mt-2.5 text-sm font-bold text-[#F8FAFC]">DEMO Mode</p>
              <p className="mt-1 text-xs text-[#94A3B8]">
                Browser demonstration datasets. Works standalone with no backend.
              </p>
            </button>

            <button
              type="button"
              onClick={() => updateSettings({ apiMode: 'mock' })}
              className={`cursor-pointer rounded-xl border p-4 text-left transition-all ${
                settings.apiMode === 'mock'
                  ? 'border-[#8B5CF6]/55 bg-[#8B5CF6]/15 shadow-glow-primary'
                  : 'border-white/[0.08] bg-[#0D1222]/80 hover:border-white/20'
              }`}
            >
              <div className="flex items-center justify-between">
                <PlugZap className="h-4 w-4 text-[#C4B5FD]" />
                <span className="font-mono text-[10px] text-[#94A3B8]">FastAPI</span>
              </div>
              <p className="mt-2.5 text-sm font-bold text-[#F8FAFC]">MOCK BACKEND</p>
              <p className="mt-1 text-xs text-[#94A3B8]">
                Calls FastAPI mock service without connecting to Colab GPU.
              </p>
            </button>

            <button
              type="button"
              onClick={() => updateSettings({ apiMode: 'live' })}
              className={`cursor-pointer rounded-xl border p-4 text-left transition-all ${
                settings.apiMode === 'live'
                  ? 'border-[#22D3EE]/55 bg-[#22D3EE]/15 shadow-glow-accent'
                  : 'border-white/[0.08] bg-[#0D1222]/80 hover:border-white/20'
              }`}
            >
              <div className="flex items-center justify-between">
                <Cloud className="h-4 w-4 text-[#22D3EE]" />
                <span className="font-mono text-[10px] text-[#67E8F9]">Qwen2.5</span>
              </div>
              <p className="mt-2.5 text-sm font-bold text-[#F8FAFC]">LIVE COLAB</p>
              <p className="mt-1 text-xs text-[#94A3B8]">
                Routes FastAPI <code className="font-mono">/api/retrieve</code> to Colab LoRA runtime.
              </p>
            </button>
          </div>

          {/* FastAPI URL + Health Check */}
          <div className="space-y-3">
            <label htmlFor="backend-url" className="block text-xs font-semibold text-[#F8FAFC]">
              FastAPI Backend Base URL
            </label>
            <div className="flex flex-col gap-2.5 sm:flex-row">
              <input
                id="backend-url"
                type="url"
                value={settings.backendBaseUrl}
                onChange={(e) => updateSettings({ backendBaseUrl: e.target.value })}
                placeholder="http://localhost:8000"
                className="flex-1 rounded-xl border border-white/[0.1] bg-[#0D1222]/90 px-3.5 py-2.5 font-mono text-xs text-[#F8FAFC] placeholder-[#64748B] focus:border-[#22D3EE]/60 focus:outline-none sm:text-sm"
              />
              <button
                type="button"
                disabled={testing}
                onClick={() => void handleTestConnection()}
                className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl border border-[#22D3EE]/40 bg-[#22D3EE]/15 px-4 py-2.5 text-xs font-semibold text-[#67E8F9] transition-colors hover:bg-[#22D3EE]/25 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <Activity className="h-4 w-4" />
                {testing ? 'Testing...' : 'Test /api/health'}
              </button>
            </div>
          </div>

          {/* Security Notice */}
          <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.08] bg-[#0D1222]/85 p-3.5 text-xs text-[#94A3B8]">
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#22D3EE]" />
            <span>
              Colab tunnel URLs and API keys (<code className="font-mono text-[#F8FAFC]">STAIR_COLAB_URL</code>,{' '}
              <code className="font-mono text-[#F8FAFC]">STAIR_COLAB_API_KEY</code>) are configured strictly via server environment variables in{' '}
              <code className="font-mono text-[#F8FAFC]">backend/.env</code> and are never exposed in frontend code.
            </span>
          </div>

          {healthResult && (
            <div
              className={`flex items-start gap-3 rounded-xl border p-3.5 text-xs ${
                settings.apiMode === 'live' && !healthResult.modelConnected
                  ? 'border-amber-400/35 bg-amber-400/10'
                  : 'border-emerald-500/35 bg-emerald-500/10'
              }`}
            >
              <CheckCircle2
                className={`mt-0.5 h-4 w-4 shrink-0 ${
                  settings.apiMode === 'live' && !healthResult.modelConnected
                    ? 'text-amber-300'
                    : 'text-emerald-300'
                }`}
              />
              <div>
                <p className="font-bold text-[#F8FAFC]">{healthResult.service}</p>
                <p className="mt-0.5 text-[#CBD5E1]">{healthResult.message}</p>
                <p className="mt-1 font-mono text-[11px] text-[#94A3B8]">
                  Mode: {healthResult.mode} · Model Connected:{' '}
                  {healthResult.modelConnected ? 'Yes' : 'No'} · Colab Status:{' '}
                  {healthResult.colabStatus ?? 'n/a'}
                </p>
              </div>
            </div>
          )}

          {healthError && (
            <div className="flex items-start gap-3 rounded-xl border border-rose-500/35 bg-rose-500/10 p-3.5 text-xs">
              <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-300" />
              <div>
                <p className="font-bold text-rose-200">Backend Unreachable</p>
                <p className="mt-0.5 text-[#CBD5E1]">{healthError}</p>
                <p className="mt-1 text-[#94A3B8]">
                  Start FastAPI via <code className="font-mono">uvicorn app.main:app --port 8000</code> inside <code className="font-mono">backend/</code>, or select DEMO Mode.
                </p>
              </div>
            </div>
          )}
        </GlassCard>

        {/* UI Preferences */}
        <GlassCard className="space-y-4 p-6 lg:col-span-5">
          <div className="flex items-center gap-2.5 border-b border-white/[0.07] pb-4">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-[#3B82F6]/35 bg-[#3B82F6]/15 text-[#93C5FD]">
              <Sliders className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#F8FAFC]">Interface Preferences</h2>
              <p className="text-xs text-[#94A3B8]">Customize explorer &amp; demo behavior</p>
            </div>
          </div>

          <div className="space-y-3">
            <label className="flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
              <div>
                <p className="text-sm font-semibold text-[#F8FAFC]">Show Section Aliases</p>
                <p className="text-xs text-[#94A3B8]">
                  Display 2-character alias badges (e.g., Bi, AG) in Knowledge Explorer
                </p>
              </div>
              <input
                type="checkbox"
                checked={settings.showAliases}
                onChange={(e) => updateSettings({ showAliases: e.target.checked })}
                className="h-4 w-4 accent-[#8B5CF6]"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
              <div>
                <p className="text-sm font-semibold text-[#F8FAFC]">Simulate Inference Pacing</p>
                <p className="text-xs text-[#94A3B8]">
                  Show pipeline animation briefly when running DEMO mode queries
                </p>
              </div>
              <input
                type="checkbox"
                checked={settings.simulateLatency}
                onChange={(e) => updateSettings({ simulateLatency: e.target.checked })}
                className="h-4 w-4 accent-[#8B5CF6]"
              />
            </label>

            <label className="flex cursor-pointer items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-white/[0.02] p-3.5">
              <div>
                <p className="text-sm font-semibold text-[#F8FAFC]">Show Demo Badges</p>
                <p className="text-xs text-[#94A3B8]">
                  Highlight wherever demonstration datasets are shown instead of live GPU outputs
                </p>
              </div>
              <input
                type="checkbox"
                checked={settings.showDemoWatermarks}
                onChange={(e) => updateSettings({ showDemoWatermarks: e.target.checked })}
                className="h-4 w-4 accent-[#8B5CF6]"
              />
            </label>
          </div>
        </GlassCard>
      </div>

      {/* FastAPI Endpoints Reference */}
      <GlassCard className="p-6">
        <div className="border-b border-white/[0.07] pb-3">
          <h2 className="text-base font-bold text-[#F8FAFC]">FastAPI Integration Contract</h2>
          <p className="text-xs text-[#94A3B8]">
            Endpoints implemented in <code className="font-mono text-[#22D3EE]">backend/app/routers/api.py</code>
          </p>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {FASTAPI_ENDPOINTS.map((ep) => (
            <div
              key={ep.path}
              className="rounded-xl border border-white/[0.07] bg-[#0D1222]/85 p-3.5"
            >
              <div className="flex items-center gap-2">
                <span
                  className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                    ep.method === 'POST'
                      ? 'bg-[#8B5CF6]/20 text-[#C4B5FD]'
                      : 'bg-[#22D3EE]/15 text-[#67E8F9]'
                  }`}
                >
                  {ep.method}
                </span>
                <code className="font-mono text-xs font-semibold text-[#F8FAFC]">{ep.path}</code>
              </div>
              <p className="mt-2 text-xs text-[#94A3B8]">{ep.desc}</p>
            </div>
          ))}
        </div>
      </GlassCard>
    </div>
  );
}

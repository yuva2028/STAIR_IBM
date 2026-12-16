import React, { createContext, useContext, useEffect, useState } from 'react';
import type { ApiMode, AppSettings } from '../types/stair';

const STORAGE_KEY = 'stair_v5_dashboard_settings';

const ENV_BACKEND_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim().replace(/\/+$/, '');

const DEFAULT_SETTINGS: AppSettings = {
  apiMode: 'server',
  backendBaseUrl: ENV_BACKEND_URL || 'http://localhost:8000',
  showAliases: true,
  simulateLatency: true,
  showDemoWatermarks: true,
};

function normalizeApiMode(raw: unknown): ApiMode {
  if (raw === 'server' || raw === 'demo' || raw === 'mock' || raw === 'live') return raw;
  if (raw === 'fastapi') return 'server';
  return 'server';
}

interface SettingsContextValue {
  settings: AppSettings;
  updateSettings: (patch: Partial<AppSettings>) => void;
  resetSettings: () => void;
}

const SettingsContext = createContext<SettingsContextValue | undefined>(undefined);

export function SettingsProvider({ children }: { children: React.ReactNode }) {
  const [settings, setSettings] = useState<AppSettings>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<AppSettings>;
        return {
          ...DEFAULT_SETTINGS,
          ...parsed,
          apiMode: normalizeApiMode(parsed.apiMode),
        };
      }
    } catch {
      // Ignore invalid local storage state
    }
    return DEFAULT_SETTINGS;
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // Ignore persistence failures
    }
  }, [settings]);

  const updateSettings = (patch: Partial<AppSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  };

  const resetSettings = () => {
    setSettings(DEFAULT_SETTINGS);
  };

  return (
    <SettingsContext.Provider value={{ settings, updateSettings, resetSettings }}>
      {children}
    </SettingsContext.Provider>
  );
}

export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) {
    throw new Error('useSettings must be used inside SettingsProvider');
  }
  return ctx;
}

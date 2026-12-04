import { defineConfig, devices } from '@playwright/test'

// End-to-end demo checks (spec 013 T076): the API runs on fixture data, the built app is served by it.
const PORT = Number(process.env.E2E_PORT ?? 8765)

export default defineConfig({
  testDir: './e2e',
  timeout: 120_000,
  use: { baseURL: `http://127.0.0.1:${PORT}`, trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    command: `cd .. && .venv/bin/python -m tests.api.e2e_server --port ${PORT}`,
    url: `http://127.0.0.1:${PORT}/api/meta`,
    timeout: 120_000,
    reuseExistingServer: !process.env.CI,
  },
})

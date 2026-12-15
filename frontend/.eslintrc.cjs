/* ESLint config for the MyAria-i frontend (Vite + React 18, plain JS/JSX).
 * Tuned to surface real correctness bugs (hooks, undefined vars, unreachable
 * code) rather than stylistic noise. PropTypes is intentionally off: this is a
 * plain-JS codebase that does not use runtime prop validation. */
module.exports = {
  root: true,
  env: { browser: true, es2020: true, node: true },
  extends: [
    'eslint:recommended',
    'plugin:react/recommended',
    'plugin:react/jsx-runtime',
    'plugin:react-hooks/recommended',
  ],
  ignorePatterns: ['dist', 'build', 'node_modules', '.eslintrc.cjs', 'vite.config.*'],
  parserOptions: { ecmaVersion: 'latest', sourceType: 'module' },
  settings: { react: { version: '18.2' } },
  plugins: ['react-refresh'],
  rules: {
    // Real-bug rules — keep as errors.
    'react-hooks/rules-of-hooks': 'error',
    'no-undef': 'error',
    'no-unreachable': 'error',
    'no-dupe-keys': 'error',
    'no-cond-assign': 'error',

    // Likely-bug rules — warn so they surface without blocking the build.
    'react-hooks/exhaustive-deps': 'warn',
    'no-unused-vars': ['warn', { argsIgnorePattern: '^_', varsIgnorePattern: '^_' }],
    'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],

    // Off: noise for a plain-JS React codebase that doesn't use PropTypes.
    'react/prop-types': 'off',
    'react/no-unescaped-entities': 'off',
    'react/display-name': 'off',
  },
}

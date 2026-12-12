/* ESLint flat config for the reviewer frontend.
 *
 * It replaces .eslintrc.cjs, which only ESLint 8 could read: ESLint 9 dropped the
 * eslintrc format, and ESLint 8 kept glob@7 in the lockfile through
 * file-entry-cache@6 -> flat-cache@3 -> rimraf@3 (GHSA-c6wh-w8c3-cv3g).
 * The presets are the same as before: eslint:recommended, react's recommended +
 * jsx-runtime presets, react-hooks' rules-of-hooks (error) and exhaustive-deps
 * (warn), and the two rules this codebase turns off. eslint:recommended is
 * ESLint 9's own set, taken as is: it drops no-extra-semi,
 * no-mixed-spaces-and-tabs, no-new-symbol and no-inner-declarations, adds
 * no-constant-binary-expression, no-empty-static-block,
 * no-new-native-nonconstructor and no-unused-private-class-members, lets
 * `while (true)` pass no-constant-condition, and makes no-unused-vars report
 * unused catch bindings.
 */
import js from '@eslint/js'
import globals from 'globals'
import react from 'eslint-plugin-react'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'

// Build/config files run in Node, not the browser, so `process` is defined and
// browser globals are not. `**/` keeps the old override's match-any-directory
// behaviour (eslintrc matched a slash-free pattern against the basename).
const NODE_FILES = ['**/vite.config.js', '**/*.config.js', '**/*.cjs']

export default [
  // The lint script lints the whole directory, so the built bundle has to be
  // excluded here or `npm run lint` lints dist/. node_modules is ignored by
  // default.
  { ignores: ['dist/', 'coverage/'] },
  {
    files: ['**/*.{js,jsx}'],
    languageOptions: {
      ecmaVersion: 'latest',
      sourceType: 'module',
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    settings: { react: { version: 'detect' } },
    plugins: {
      react,
      'react-hooks': reactHooks,
      'react-refresh': reactRefresh,
    },
    rules: {
      ...js.configs.recommended.rules,
      ...react.configs.recommended.rules,
      // The build uses @vitejs/plugin-react's automatic JSX runtime, so JSX needs
      // no React import; without this preset every JSX tag is a
      // react-in-jsx-scope error (659 of them).
      ...react.configs['jsx-runtime'].rules,
      // react-hooks' classic pair, as its old `recommended` preset had them.
      // The plugin's newer presets add the React Compiler rules; those are a
      // separate decision, not part of this migration.
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
      // This codebase does not use PropTypes anywhere: it is a deliberate style,
      // not 500 missing validations. Leaving the rule on made `npm run lint`
      // useless: the real findings were buried under prop-types noise.
      'react/prop-types': 'off',
      // This codebase deliberately colocates small helper constants and
      // formatters with the component that uses them. The rule is purely an HMR
      // nicety, and satisfying it would mean splitting working files apart.
      'react-refresh/only-export-components': 'off',
    },
  },
  {
    files: ['**/*.{js,jsx}'],
    ignores: NODE_FILES,
    languageOptions: { globals: globals.browser },
  },
  {
    // AudioWorklet processors run in AudioWorkletGlobalScope, which supplies
    // these globals: they are not browser-window globals.
    files: ['public/*-worklet.js'],
    languageOptions: {
      globals: {
        AudioWorkletProcessor: 'readonly',
        registerProcessor: 'readonly',
        sampleRate: 'readonly',
        currentFrame: 'readonly',
        currentTime: 'readonly',
      },
    },
  },
  {
    files: NODE_FILES,
    languageOptions: { globals: globals.node },
  },
]

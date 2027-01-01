import {resolve} from 'node:path'
import {defineConfig} from 'vite'

export default defineConfig({
  build: {rolldownOptions: {input: {
    main: resolve('index.html'),
    paired: resolve('paired/index.html')
  }}}
})

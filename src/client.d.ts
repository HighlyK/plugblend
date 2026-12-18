/**
 * Ambient TypeScript module declarations for importing `.blend` files directly
 * in Vite / bundler apps (`/// <reference types="plugblend/client" />`).
 */

declare module '*.blend' {
  const src: string;
  export default src;
}

declare module '*.blend?url' {
  const src: string;
  export default src;
}

declare module '*.blend?raw' {
  const raw: string;
  export default raw;
}

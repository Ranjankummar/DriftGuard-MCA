import { createContext, useContext } from 'react'

// Context used by <ToastProvider>; `const toast = useToast(); toast('Saved')` shows a notification.
export const ToastCtx = createContext(() => {})
export const useToast = () => useContext(ToastCtx)

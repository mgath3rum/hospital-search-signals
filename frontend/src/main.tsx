import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { createBrowserRouter, RouterProvider } from 'react-router-dom'
import App from './App'
import './index.css'
import DmaDashboard from './pages/DmaDashboard'
import Home from './pages/Home'
import HospitalPage from './pages/HospitalPage'
import ModelsPage from './pages/ModelsPage'
import SurgeMap from './pages/SurgeMap'

const router = createBrowserRouter([
  {
    path: '/',
    element: <App />,
    children: [
      { index: true, element: <Home /> },
      { path: 'dma/:code', element: <DmaDashboard /> },
      { path: 'surge', element: <SurgeMap /> },
      { path: 'hospital/:ccn', element: <HospitalPage /> },
      { path: 'models', element: <ModelsPage /> },
    ],
  },
])

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <RouterProvider router={router} />
  </StrictMode>,
)

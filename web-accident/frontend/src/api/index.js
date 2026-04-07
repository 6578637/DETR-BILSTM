import axios from 'axios'
import router from '@/router'
import { useAuthStore } from '@/store/auth'
import { ElMessage } from 'element-plus'

// Create axios instance
const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000',
  timeout: 180000, // 3 minutes for general requests
  headers: {
    'Content-Type': 'application/json',
    'Accept': 'application/json'
  }
})

// Request interceptor
api.interceptors.request.use(
  (config) => {
    const authStore = useAuthStore()
    const token = authStore.token
    
    if (token) {
      config.headers.Authorization = `Bearer ${token}`
    }
    
    // Add timestamp to prevent caching
    if (config.method === 'get') {
      config.params = {
        ...config.params,
        _t: Date.now()
      }
    }
    
    return config
  },
  (error) => {
    return Promise.reject(error)
  }
)

// Response interceptor
api.interceptors.response.use(
  (response) => {
    return response.data
  },
  (error) => {
    const authStore = useAuthStore()
    
    if (error.response) {
      const { status, data } = error.response
      
      // Handle 401 Unauthorized
      if (status === 401) {
        authStore.logout()
        router.push('/login')
        
        // Show error message
        if (data && data.detail) {
          ElMessage.error(data.detail || '登录已过期，请重新登录')
        }
      }
      
      // Handle 403 Forbidden
      if (status === 403) {
        ElMessage.error('权限不足，无法访问该资源')
      }
      
      // Handle 404 Not Found
      if (status === 404) {
        ElMessage.error('请求的资源不存在')
      }
      
      // Handle 500 Internal Server Error
      if (status >= 500) {
        ElMessage.error('服务器内部错误，请稍后重试')
      }
      
      // Handle validation errors
      if (status === 422 && data.detail) {
        const errors = data.detail
        if (Array.isArray(errors)) {
          errors.forEach(err => {
            ElMessage.error(`${err.loc ? err.loc.join('.') + ': ' : ''}${err.msg}`)
          })
        } else if (typeof errors === 'string') {
          ElMessage.error(errors)
        }
      }
    } else if (error.request) {
      // The request was made but no response was received
      ElMessage.error('网络连接错误，请检查网络设置')
    } else {
      // Something happened in setting up the request
      ElMessage.error('请求配置错误')
    }
    
    return Promise.reject(error)
  }
)

// API endpoints
export const authApi = {
  login: (data) => api.post('/api/v1/auth/login/json', data),
  register: (data) => api.post('/api/v1/auth/register', data),
  logout: () => api.post('/api/v1/auth/logout'),
  getCurrentUser: () => api.get('/api/v1/auth/me'),
  refreshToken: () => api.post('/api/v1/auth/refresh'),
  changePassword: (data) => api.post('/api/v1/auth/change-password', data),
  checkUsername: (username) => api.get(`/api/v1/auth/check-username/${username}`),
  checkEmail: (email) => api.get(`/api/v1/auth/check-email/${email}`),
  updateProfile: (data) => api.put('/api/v1/auth/me', data),
  uploadAvatar: (file) => {
    const formData = new FormData()
    formData.append('file', file)
    return api.post('/api/v1/auth/avatar', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    })
  },
  deleteAccount: (data) => api.delete('/api/v1/auth/account', { data }),
  exportData: () => api.get('/api/v1/auth/export-data')
}

// Health check
export const healthApi = {
  check: () => api.get('/health')
}

// User settings API
export const userApi = {
  updateProfile: (data) => api.put('/api/v1/users/profile', data),
  changePassword: (data) => api.post('/api/v1/users/password', data),
  uploadAvatar: (file) => {
    const formData = new FormData()
    formData.append('file', file)
    return api.post('/api/v1/users/avatar', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    })
  },
  getStats: () => api.get('/api/v1/users/stats'),
  exportData: () => api.get('/api/v1/users/export'),
  deleteAccount: (password) => api.delete('/api/v1/users/account', { data: { password } })
}

// Detection API
export const detectionApi = {
  // Get available models
  getModels: () => api.get('/api/v1/detection/models'),
  
  // Upload and process video
  detectAccident: (videoData, modelName) => {
    const formData = new FormData()
    formData.append('video_data', videoData)
    formData.append('model_name', modelName)
    
    return api.post('/api/v1/detection/detect', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    })
  },
  
  // Alternative method using base64
  detectAccidentBase64: (base64Video, modelName) => {
    const formData = new FormData()
    formData.append('video_data', base64Video)
    formData.append('model_name', modelName)
    
    return api.post('/api/v1/detection/detect', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      },
      timeout: 300000 // 5 minutes for video processing
    })
  },
  
  // Get detection status
  getStatus: (jobId) => api.get(`/api/v1/detection/status/${jobId}`),
  
  // Get result file
  getResultFile: (filename) => api.get(`/api/v1/detection/results/${filename}`, {
    responseType: 'blob'
  })
}

// Helper function to convert file to base64
export const fileToBase64 = (file) => {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.readAsDataURL(file)
    reader.onload = () => resolve(reader.result)
    reader.onerror = error => reject(error)
  })
}

// Export axios instance for custom requests
export default api

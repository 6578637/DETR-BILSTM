import { defineStore } from 'pinia'
import { authApi } from '@/api'
import router from '@/router'

export const useAuthStore = defineStore('auth', {
  state: () => ({
    token: localStorage.getItem('token') || null,
    user: JSON.parse(localStorage.getItem('user') || 'null'),
    isAuthenticated: !!localStorage.getItem('token')
  }),

  getters: {
    isAdmin: (state) => state.user?.role === 'admin',
    username: (state) => state.user?.username,
    userId: (state) => state.user?.id
  },

  actions: {
    setAuthData(token, user) {
      this.token = token
      this.user = user
      this.isAuthenticated = true
      
      localStorage.setItem('token', token)
      localStorage.setItem('user', JSON.stringify(user))
    },

    clearAuthData() {
      this.token = null
      this.user = null
      this.isAuthenticated = false
      
      localStorage.removeItem('token')
      localStorage.removeItem('user')
    },

    async login(credentials) {
      try {
        const response = await authApi.login(credentials)
        
        if (response.access_token) {
          // First set the token so that getCurrentUser can use it
          this.token = response.access_token
          localStorage.setItem('token', response.access_token)
          
          // Get user info
          const userResponse = await authApi.getCurrentUser()
          
          // Now set the complete auth data
          this.setAuthData(response.access_token, userResponse)
          
          // Redirect to home page
          router.push('/')
          
          return { success: true, data: userResponse }
        }
      } catch (error) {
        console.error('Login error:', error)
        // Clear token if login failed
        this.token = null
        localStorage.removeItem('token')
        return { success: false, error: error.response?.data?.detail || '登录失败' }
      }
    },

    async register(userData) {
      try {
        const response = await authApi.register(userData)
        
        // Auto login after registration
        const loginResult = await this.login({
          username: userData.username,
          password: userData.password
        })
        
        return loginResult
      } catch (error) {
        console.error('Register error:', error)
        return { success: false, error: error.response?.data?.detail || '注册失败' }
      }
    },

    async logout() {
      try {
        await authApi.logout()
      } catch (error) {
        console.error('Logout error:', error)
      } finally {
        this.clearAuthData()
        router.push('/login')
      }
    },

    async checkAuth() {
      if (!this.token) {
        return false
      }

      try {
        const user = await authApi.getCurrentUser()
        this.user = user
        return true
      } catch (error) {
        this.clearAuthData()
        return false
      }
    },

    async refreshToken() {
      try {
        const response = await authApi.refreshToken()
        if (response.access_token) {
          this.token = response.access_token
          localStorage.setItem('token', response.access_token)
          return true
        }
      } catch (error) {
        console.error('Refresh token error:', error)
        this.clearAuthData()
        return false
      }
    },

    async changePassword(passwordData) {
      try {
        await authApi.changePassword(passwordData)
        return { success: true }
      } catch (error) {
        console.error('Change password error:', error)
        return { 
          success: false, 
          error: error.response?.data?.detail || '修改密码失败' 
        }
      }
    },

    async checkUsernameAvailability(username) {
      try {
        const response = await authApi.checkUsername(username)
        return response.available
      } catch (error) {
        console.error('Check username error:', error)
        return false
      }
    },

    async checkEmailAvailability(email) {
      try {
        const response = await authApi.checkEmail(email)
        return response.available
      } catch (error) {
        console.error('Check email error:', error)
        return false
      }
    }
  }
})

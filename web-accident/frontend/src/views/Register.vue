<template>
  <div class="register-container">
    <div class="register-card">
      <div class="register-header">
        <h2 class="register-title">创建新账户</h2>
        <p class="register-subtitle">加入交通事故智能判定系统</p>
      </div>

      <el-form
        ref="registerFormRef"
        :model="registerForm"
        :rules="registerRules"
        class="register-form"
        @submit.prevent="handleRegister"
      >
        <el-form-item prop="username">
          <el-input
            v-model="registerForm.username"
            placeholder="用户名"
            size="large"
            :prefix-icon="User"
            @blur="checkUsernameAvailability"
          >
            <template #append>
              <el-button
                v-if="registerForm.username && !usernameChecking"
                :icon="Check"
                type="success"
                v-show="usernameAvailable"
                circle
                size="small"
              />
              <el-button
                v-if="registerForm.username && !usernameChecking"
                :icon="Close"
                type="danger"
                v-show="!usernameAvailable && usernameChecked"
                circle
                size="small"
              />
              <el-icon v-if="usernameChecking" class="is-loading">
                <Loading />
              </el-icon>
            </template>
          </el-input>
          <div v-if="usernameChecked && !usernameAvailable" class="form-hint error">
            用户名已被占用
          </div>
          <div v-if="usernameChecked && usernameAvailable" class="form-hint success">
            用户名可用
          </div>
        </el-form-item>

        <el-form-item prop="email">
          <el-input
            v-model="registerForm.email"
            placeholder="邮箱地址"
            size="large"
            :prefix-icon="Message"
            @blur="checkEmailAvailability"
          >
            <template #append>
              <el-button
                v-if="registerForm.email && !emailChecking"
                :icon="Check"
                type="success"
                v-show="emailAvailable"
                circle
                size="small"
              />
              <el-button
                v-if="registerForm.email && !emailChecking"
                :icon="Close"
                type="danger"
                v-show="!emailAvailable && emailChecked"
                circle
                size="small"
              />
              <el-icon v-if="emailChecking" class="is-loading">
                <Loading />
              </el-icon>
            </template>
          </el-input>
          <div v-if="emailChecked && !emailAvailable" class="form-hint error">
            邮箱已被注册
          </div>
          <div v-if="emailChecked && emailAvailable" class="form-hint success">
            邮箱可用
          </div>
        </el-form-item>

        <el-form-item prop="password">
          <el-input
            v-model="registerForm.password"
            type="password"
            placeholder="密码"
            size="large"
            :prefix-icon="Lock"
            show-password
          />
          <div class="form-hint">
            密码至少6个字符，建议包含字母、数字和特殊字符
          </div>
        </el-form-item>

        <el-form-item prop="confirmPassword">
          <el-input
            v-model="registerForm.confirmPassword"
            type="password"
            placeholder="确认密码"
            size="large"
            :prefix-icon="Lock"
            show-password
          />
        </el-form-item>

        <el-form-item prop="agreement">
          <el-checkbox v-model="registerForm.agreement">
            我已阅读并同意
            <router-link to="/terms" class="agreement-link">服务条款</router-link>
            和
            <router-link to="/privacy" class="agreement-link">隐私政策</router-link>
          </el-checkbox>
        </el-form-item>

        <el-form-item>
          <el-button
            type="primary"
            size="large"
            class="register-button"
            :loading="loading"
            :disabled="!isFormValid"
            @click="handleRegister"
          >
            注册
          </el-button>
        </el-form-item>

        <div class="register-footer">
          <p>
            已有账户？
            <router-link to="/login" class="login-link">
              立即登录
            </router-link>
          </p>
        </div>
      </el-form>
    </div>

    <div class="register-background">
      <div class="background-overlay"></div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive, computed, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { 
  User, Lock, Message, Check, Close, Loading 
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'

const router = useRouter()
const authStore = useAuthStore()

const registerFormRef = ref()
const loading = ref(false)
const usernameChecking = ref(false)
const emailChecking = ref(false)
const usernameChecked = ref(false)
const emailChecked = ref(false)
const usernameAvailable = ref(false)
const emailAvailable = ref(false)

const registerForm = reactive({
  username: '',
  email: '',
  password: '',
  confirmPassword: '',
  agreement: false
})

const validateUsername = async (rule, value, callback) => {
  if (!value) {
    callback(new Error('请输入用户名'))
  } else if (value.length < 3) {
    callback(new Error('用户名至少3个字符'))
  } else if (!/^[a-zA-Z0-9_-]+$/.test(value)) {
    callback(new Error('用户名只能包含字母、数字、下划线和连字符'))
  } else {
    callback()
  }
}

const validateEmail = (rule, value, callback) => {
  if (!value) {
    callback(new Error('请输入邮箱地址'))
  } else if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) {
    callback(new Error('请输入有效的邮箱地址'))
  } else {
    callback()
  }
}

const validatePassword = (rule, value, callback) => {
  if (!value) {
    callback(new Error('请输入密码'))
  } else if (value.length < 6) {
    callback(new Error('密码至少6个字符'))
  } else {
    callback()
  }
}

const validateConfirmPassword = (rule, value, callback) => {
  if (!value) {
    callback(new Error('请确认密码'))
  } else if (value !== registerForm.password) {
    callback(new Error('两次输入的密码不一致'))
  } else {
    callback()
  }
}

const validateAgreement = (rule, value, callback) => {
  if (!value) {
    callback(new Error('请同意服务条款和隐私政策'))
  } else {
    callback()
  }
}

const registerRules = {
  username: [
    { validator: validateUsername, trigger: 'blur' }
  ],
  email: [
    { validator: validateEmail, trigger: 'blur' }
  ],
  password: [
    { validator: validatePassword, trigger: 'blur' }
  ],
  confirmPassword: [
    { validator: validateConfirmPassword, trigger: 'blur' }
  ],
  agreement: [
    { validator: validateAgreement, trigger: 'change' }
  ]
}

const isFormValid = computed(() => {
  return (
    registerForm.username &&
    registerForm.email &&
    registerForm.password &&
    registerForm.confirmPassword &&
    registerForm.agreement &&
    usernameAvailable.value &&
    emailAvailable.value
  )
})

const checkUsernameAvailability = async () => {
  if (!registerForm.username || registerForm.username.length < 3) {
    return
  }

  usernameChecking.value = true
  try {
    const available = await authStore.checkUsernameAvailability(registerForm.username)
    usernameAvailable.value = available
    usernameChecked.value = true
    
    if (!available) {
      ElMessage.warning('用户名已被占用，请尝试其他用户名')
    }
  } catch (error) {
    console.error('Check username error:', error)
  } finally {
    usernameChecking.value = false
  }
}

const checkEmailAvailability = async () => {
  if (!registerForm.email || !registerForm.email.includes('@')) {
    return
  }

  emailChecking.value = true
  try {
    const available = await authStore.checkEmailAvailability(registerForm.email)
    emailAvailable.value = available
    emailChecked.value = true
    
    if (!available) {
      ElMessage.warning('邮箱已被注册，请使用其他邮箱或尝试登录')
    }
  } catch (error) {
    console.error('Check email error:', error)
  } finally {
    emailChecking.value = false
  }
}

const handleRegister = async () => {
  if (!registerFormRef.value) return
  
  try {
    await registerFormRef.value.validate()
    
    if (!usernameAvailable.value || !emailAvailable.value) {
      ElMessage.warning('请检查用户名和邮箱的可用性')
      return
    }
    
    loading.value = true
    
    const result = await authStore.register({
      username: registerForm.username,
      email: registerForm.email,
      password: registerForm.password
    })
    
    if (result.success) {
      ElMessage.success('注册成功！已自动登录')
      router.push('/')
    } else {
      ElMessage.error(result.error || '注册失败')
    }
  } catch (error) {
    console.error('Register error:', error)
    if (error.response?.data?.detail) {
      ElMessage.error(error.response.data.detail)
    }
  } finally {
    loading.value = false
  }
}

// Watch for username changes
watch(() => registerForm.username, () => {
  usernameChecked.value = false
  usernameAvailable.value = false
})

// Watch for email changes
watch(() => registerForm.email, () => {
  emailChecked.value = false
  emailAvailable.value = false
})
</script>

<style lang="scss" scoped>
.register-container {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  position: relative;
  overflow: hidden;
  padding: 20px;
}

.register-background {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
  z-index: -1;
}

.background-overlay {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.3);
}

.register-card {
  width: 100%;
  max-width: 480px;
  background: white;
  border-radius: 12px;
  box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
  padding: 40px;
  z-index: 1;
}

.register-header {
  text-align: center;
  margin-bottom: 40px;
}

.register-title {
  font-size: 28px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 8px;
  background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

.register-subtitle {
  font-size: 16px;
  color: #909399;
  margin: 0;
}

.register-form {
  .el-form-item {
    margin-bottom: 24px;
  }
}

.form-hint {
  font-size: 12px;
  margin-top: 4px;
  
  &.error {
    color: #f56c6c;
  }
  
  &.success {
    color: #67c23a;
  }
}

.agreement-link {
  color: #409eff;
  text-decoration: none;
  
  &:hover {
    color: #66b1ff;
    text-decoration: underline;
  }
}

.register-button {
  width: 100%;
  height: 48px;
  font-size: 16px;
  font-weight: 500;
  background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
  border: none;
  
  &:hover:not(:disabled) {
    opacity: 0.9;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(240, 147, 251, 0.4);
  }
  
  &:active:not(:disabled) {
    transform: translateY(0);
  }
  
  &:disabled {
    opacity: 0.6;
    cursor: not-allowed;
  }
}

.register-footer {
  text-align: center;
  margin-top: 24px;
  padding-top: 24px;
  border-top: 1px solid #ebeef5;
  
  p {
    color: #909399;
    font-size: 14px;
    margin: 0;
  }
}

.login-link {
  color: #409eff;
  text-decoration: none;
  font-weight: 500;
  
  &:hover {
    color: #66b1ff;
    text-decoration: underline;
  }
}

// Responsive design
@media (max-width: 480px) {
  .register-card {
    padding: 30px 24px;
  }
  
  .register-title {
    font-size: 24px;
  }
  
  .register-subtitle {
    font-size: 14px;
  }
}
</style>

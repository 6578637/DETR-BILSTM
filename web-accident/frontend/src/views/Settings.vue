<template>
  <div class="settings-container">
    <!-- Navigation Bar -->
    <nav class="navbar">
      <div class="container">
        <div class="navbar-content">
          <div class="navbar-brand">
            <router-link to="/" class="brand-link">
              <span class="brand-icon">🚗</span>
              <span class="brand-text">交通事故智能判定系统</span>
            </router-link>
          </div>
          
          <div class="navbar-menu">
            <router-link to="/" class="nav-link">首页</router-link>
            <router-link to="/dashboard" class="nav-link">仪表板</router-link>
            <router-link to="/settings" class="nav-link active">设置</router-link>
          </div>
          
          <div class="navbar-actions">
            <el-dropdown @command="handleUserCommand">
              <span class="user-dropdown">
                <el-avatar :size="32" :src="user?.avatar_url" class="user-avatar">
                  {{ user?.username?.charAt(0)?.toUpperCase() }}
                </el-avatar>
                <span class="user-name">{{ user?.username }}</span>
                <el-icon class="el-icon--right">
                  <arrow-down />
                </el-icon>
              </span>
              <template #dropdown>
                <el-dropdown-menu>
                  <el-dropdown-item command="dashboard">
                    <el-icon><User /></el-icon>
                    个人中心
                  </el-dropdown-item>
                  <el-dropdown-item command="settings">
                    <el-icon><Setting /></el-icon>
                    设置
                  </el-dropdown-item>
                  <el-dropdown-item divided command="logout">
                    <el-icon><SwitchButton /></el-icon>
                    退出登录
                  </el-dropdown-item>
                </el-dropdown-menu>
              </template>
            </el-dropdown>
          </div>
        </div>
      </div>
    </nav>

    <div class="settings-content">
      <div class="container">
        <div class="settings-header">
          <h1 class="settings-title">账户设置</h1>
          <p class="settings-subtitle">管理您的个人信息和账户设置</p>
        </div>

        <div class="settings-grid">
          <!-- 左侧导航 -->
          <div class="settings-sidebar">
            <div class="sidebar-nav">
              <button 
                v-for="tab in tabs" 
                :key="tab.id"
                class="nav-item"
                :class="{ active: activeTab === tab.id }"
                @click="activeTab = tab.id"
              >
                <el-icon class="nav-icon">
                  <component :is="tab.icon" />
                </el-icon>
                <span class="nav-text">{{ tab.name }}</span>
              </button>
            </div>
          </div>

          <!-- 右侧内容 -->
          <div class="settings-main">
            <!-- 个人信息 -->
            <div v-if="activeTab === 'profile'" class="settings-section">
              <div class="section-header">
                <h2 class="section-title">个人信息</h2>
                <p class="section-description">更新您的个人资料信息</p>
              </div>

              <div class="profile-form">
                <!-- 头像上传 -->
                <div class="avatar-upload">
                  <div class="avatar-preview">
                    <el-avatar :size="120" :src="form.avatar_url" class="profile-avatar">
                      {{ form.username?.charAt(0)?.toUpperCase() }}
                    </el-avatar>
                  </div>
                  <div class="avatar-actions">
                    <el-upload
                      class="avatar-uploader"
                      :action="avatarUploadUrl"
                      :show-file-list="false"
                      :on-success="handleAvatarSuccess"
                      :before-upload="beforeAvatarUpload"
                      :headers="uploadHeaders"
                    >
                      <el-button type="primary" size="small">
                        <el-icon><Upload /></el-icon>
                        上传新头像
                      </el-button>
                    </el-upload>
                    <el-button 
                      v-if="form.avatar_url" 
                      type="danger" 
                      size="small" 
                      @click="removeAvatar"
                    >
                      <el-icon><Delete /></el-icon>
                      移除头像
                    </el-button>
                    <p class="upload-hint">支持 JPG、PNG 等图片格式</p>
                  </div>
                </div>

                <!-- 基本信息表单 -->
                <el-form 
                  ref="profileFormRef"
                  :model="form" 
                  :rules="profileRules" 
                  label-width="120px"
                  class="profile-form-fields"
                >
                  <el-form-item label="用户名" prop="username">
                    <el-input 
                      v-model="form.username" 
                      placeholder="请输入用户名"
                      :disabled="isSubmitting"
                    />
                    <div class="form-hint">用户名用于登录和显示，3-50个字符</div>
                  </el-form-item>

                  <el-form-item label="邮箱地址" prop="email">
                    <el-input 
                      v-model="form.email" 
                      type="email"
                      placeholder="请输入邮箱地址"
                      :disabled="isSubmitting"
                    />
                    <div class="form-hint">用于接收系统通知和找回密码</div>
                  </el-form-item>

                  <el-form-item label="账户状态">
                    <el-tag :type="user?.is_active ? 'success' : 'danger'" size="large">
                      {{ user?.is_active ? '活跃' : '已禁用' }}
                    </el-tag>
                  </el-form-item>

                  <el-form-item label="注册时间">
                    <span class="readonly-field">{{ formatDate(user?.created_at) }}</span>
                  </el-form-item>

                  <el-form-item label="最后更新">
                    <span class="readonly-field">{{ formatDate(user?.updated_at) }}</span>
                  </el-form-item>

                  <el-form-item>
                    <el-button 
                      type="primary" 
                      :loading="isSubmitting"
                      @click="updateProfile"
                    >
                      保存更改
                    </el-button>
                    <el-button @click="resetForm">重置</el-button>
                  </el-form-item>
                </el-form>
              </div>
            </div>

            <!-- 安全设置 -->
            <div v-if="activeTab === 'security'" class="settings-section">
              <div class="section-header">
                <h2 class="section-title">安全设置</h2>
                <p class="section-description">管理您的账户安全</p>
              </div>

              <div class="security-form">
                <el-form 
                  ref="passwordFormRef"
                  :model="passwordForm" 
                  :rules="passwordRules" 
                  label-width="120px"
                >
                  <el-form-item label="当前密码" prop="current_password">
                    <el-input 
                      v-model="passwordForm.current_password" 
                      type="password"
                      placeholder="请输入当前密码"
                      show-password
                      :disabled="isPasswordSubmitting"
                    />
                  </el-form-item>

                  <el-form-item label="新密码" prop="new_password">
                    <el-input 
                      v-model="passwordForm.new_password" 
                      type="password"
                      placeholder="请输入新密码"
                      show-password
                      :disabled="isPasswordSubmitting"
                    />
                    <div class="form-hint">密码长度至少6个字符</div>
                  </el-form-item>

                  <el-form-item label="确认新密码" prop="confirm_password">
                    <el-input 
                      v-model="passwordForm.confirm_password" 
                      type="password"
                      placeholder="请再次输入新密码"
                      show-password
                      :disabled="isPasswordSubmitting"
                    />
                  </el-form-item>

                  <el-form-item>
                    <el-button 
                      type="primary" 
                      :loading="isPasswordSubmitting"
                      @click="changePassword"
                    >
                      修改密码
                    </el-button>
                    <el-button @click="resetPasswordForm">重置</el-button>
                  </el-form-item>
                </el-form>

                <div class="security-tips">
                  <h3 class="tips-title">安全提示</h3>
                  <ul class="tips-list">
                    <li>定期更换密码，建议每3个月更换一次</li>
                    <li>不要使用与其他网站相同的密码</li>
                    <li>密码应包含字母、数字和特殊字符</li>
                    <li>不要在公共设备上保存登录信息</li>
                  </ul>
                </div>
              </div>
            </div>

            <!-- 账户信息 -->
            <div v-if="activeTab === 'account'" class="settings-section">
              <div class="section-header">
                <h2 class="section-title">账户信息</h2>
                <p class="section-description">查看您的账户详情</p>
              </div>

              <div class="account-info">
                <div class="info-grid">
                  <div class="info-item">
                    <span class="info-label">用户ID</span>
                    <span class="info-value">{{ user?.id }}</span>
                  </div>
                  <div class="info-item">
                    <span class="info-label">用户角色</span>
                    <el-tag :type="user?.role === 'admin' ? 'danger' : 'primary'" size="large">
                      {{ user?.role === 'admin' ? '管理员' : '普通用户' }}
                    </el-tag>
                  </div>
                  <div class="info-item">
                    <span class="info-label">账户状态</span>
                    <el-tag :type="user?.is_active ? 'success' : 'danger'" size="large">
                      {{ user?.is_active ? '活跃' : '已禁用' }}
                    </el-tag>
                  </div>
                  <div class="info-item">
                    <span class="info-label">注册时间</span>
                    <span class="info-value">{{ formatDate(user?.created_at) }}</span>
                  </div>
                  <div class="info-item">
                    <span class="info-label">最后登录</span>
                    <span class="info-value">{{ formatDate(user?.updated_at) }}</span>
                  </div>
                </div>

                <div class="account-actions">
                  <h3 class="actions-title">账户操作</h3>
                  <div class="actions-grid">
                    <el-button type="warning" @click="exportData">
                      <el-icon><Download /></el-icon>
                      导出个人数据
                    </el-button>
                    <el-button type="danger" @click="showDeleteDialog">
                      <el-icon><Delete /></el-icon>
                      注销账户
                    </el-button>
                  </div>
                  <p class="actions-warning">
                    注意：账户注销后将无法恢复，所有数据将被永久删除。
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 删除账户确认对话框 -->
    <el-dialog
      v-model="deleteDialogVisible"
      title="确认注销账户"
      width="400px"
      :close-on-click-modal="false"
    >
      <div class="delete-dialog-content">
        <el-alert
          title="警告"
          type="error"
          description="此操作将永久删除您的账户和所有相关数据，无法恢复！"
          show-icon
          :closable="false"
        />
        
        <div class="delete-confirm">
          <p>请输入您的密码以确认注销账户：</p>
          <el-input
            v-model="deletePassword"
            type="password"
            placeholder="请输入密码"
            show-password
          />
        </div>
      </div>
      
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="deleteDialogVisible = false">取消</el-button>
          <el-button 
            type="danger" 
            :loading="isDeleting"
            :disabled="!deletePassword"
            @click="confirmDeleteAccount"
          >
            确认注销
          </el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { 
  User, Setting, SwitchButton, ArrowDown,
  Upload, Delete, Download, UserFilled,
  Lock, InfoFilled
} from '@element-plus/icons-vue'
import { useAuthStore } from '@/store/auth'
import { authApi } from '@/api'

const router = useRouter()
const authStore = useAuthStore()

// 用户信息
const user = computed(() => authStore.user)

// 标签页
const tabs = [
  { id: 'profile', name: '个人信息', icon: UserFilled },
  { id: 'security', name: '安全设置', icon: Lock },
  { id: 'account', name: '账户信息', icon: InfoFilled }
]

const activeTab = ref('profile')

// 表单引用
const profileFormRef = ref(null)
const passwordFormRef = ref(null)

// 个人信息表单
const form = reactive({
  username: '',
  email: '',
  avatar_url: ''
})

const isSubmitting = ref(false)

// 密码表单
const passwordForm = reactive({
  current_password: '',
  new_password: '',
  confirm_password: ''
})

const isPasswordSubmitting = ref(false)

// 删除账户相关
const deleteDialogVisible = ref(false)
const deletePassword = ref('')
const isDeleting = ref(false)

// 表单验证规则
const profileRules = {
  username: [
    { required: true, message: '请输入用户名', trigger: 'blur' },
    { min: 3, max: 50, message: '用户名长度在 3 到 50 个字符', trigger: 'blur' }
  ],
  email: [
    { required: true, message: '请输入邮箱地址', trigger: 'blur' },
    { type: 'email', message: '请输入正确的邮箱地址', trigger: 'blur' }
  ]
}

const passwordRules = {
  current_password: [
    { required: true, message: '请输入当前密码', trigger: 'blur' }
  ],
  new_password: [
    { required: true, message: '请输入新密码', trigger: 'blur' },
    { min: 6, message: '密码长度至少6个字符', trigger: 'blur' }
  ],
  confirm_password: [
    { required: true, message: '请确认新密码', trigger: 'blur' },
    { 
      validator: (rule, value, callback) => {
        if (value !== passwordForm.new_password) {
          callback(new Error('两次输入的密码不一致'))
        } else {
          callback()
        }
      },
      trigger: 'blur'
    }
  ]
}

// 初始化表单数据
const initForm = () => {
  if (user.value) {
    form.username = user.value.username || ''
    form.email = user.value.email || ''
    form.avatar_url = user.value.avatar_url || ''
  }
}

// 格式化日期
const formatDate = (dateString) => {
  if (!dateString) return '未知'
  const date = new Date(dateString)
  return date.toLocaleString('zh-CN')
}

// 更新个人信息
const updateProfile = async () => {
  if (!profileFormRef.value) return
  
  try {
    await profileFormRef.value.validate()
    isSubmitting.value = true
    
    // 调用API更新用户信息
    await authApi.updateProfile(form)
    
    // 更新本地用户信息
    await authStore.fetchUserInfo()
    ElMessage.success('个人信息更新成功')
  } catch (error) {
    console.error('更新个人信息失败:', error)
    ElMessage.error(error.response?.data?.detail || '更新失败，请稍后重试')
  } finally {
    isSubmitting.value = false
  }
}

// 重置个人信息表单
const resetForm = () => {
  initForm()
  if (profileFormRef.value) {
    profileFormRef.value.clearValidate()
  }
}

// 修改密码
const changePassword = async () => {
  if (!passwordFormRef.value) return
  
  try {
    await passwordFormRef.value.validate()
    isPasswordSubmitting.value = true
    
    await authApi.changePassword({
      current_password: passwordForm.current_password,
      new_password: passwordForm.new_password
    })
    
    ElMessage.success('密码修改成功')
    resetPasswordForm()
  } catch (error) {
    console.error('修改密码失败:', error)
    ElMessage.error(error.response?.data?.detail || '密码修改失败，请稍后重试')
  } finally {
    isPasswordSubmitting.value = false
  }
}

// 重置密码表单
const resetPasswordForm = () => {
  passwordForm.current_password = ''
  passwordForm.new_password = ''
  passwordForm.confirm_password = ''
  if (passwordFormRef.value) {
    passwordFormRef.value.clearValidate()
  }
}

// 头像上传处理
const handleAvatarSuccess = (response) => {
  if (response && response.url) {
    form.avatar_url = response.url
    ElMessage.success('头像上传成功')
  } else {
    ElMessage.error('头像上传失败')
  }
}

// 移除头像
const removeAvatar = () => {
  ElMessageBox.confirm(
    '确定要移除头像吗？',
    '确认',
    {
      confirmButtonText: '确定',
      cancelButtonText: '取消',
      type: 'warning'
    }
  ).then(() => {
    form.avatar_url = ''
    ElMessage.success('头像已移除')
  }).catch(() => {
    // 用户取消
  })
}

// 显示删除账户对话框
const showDeleteDialog = () => {
  deleteDialogVisible.value = true
  deletePassword.value = ''
}

// 确认删除账户
const confirmDeleteAccount = async () => {
  if (!deletePassword.value) {
    ElMessage.warning('请输入密码')
    return
  }
  
  try {
    isDeleting.value = true
    
    // 调用API删除账户
    await authApi.deleteAccount({
      current_password: deletePassword.value,
      new_password: deletePassword.value // 后端需要new_password字段，但不会被使用
    })
    
    ElMessage.success('账户已注销')
    deleteDialogVisible.value = false
    // 退出登录
    await authStore.logout()
    router.push('/')
  } catch (error) {
    console.error('删除账户失败:', error)
    ElMessage.error(error.response?.data?.detail || '删除账户失败，请检查密码是否正确')
  } finally {
    isDeleting.value = false
  }
}

// 导出数据
const exportData = async () => {
  try {
    ElMessage.info('正在准备导出数据...')
    
    // 调用API导出数据
    await authApi.exportData()
    
    ElMessage.success('数据导出请求已提交，请查看邮箱')
  } catch (error) {
    console.error('导出数据失败:', error)
    ElMessage.error(error.response?.data?.detail || '导出数据失败，请稍后重试')
  }
}

// 用户命令处理
const handleUserCommand = async (command) => {
  switch (command) {
    case 'dashboard':
      router.push('/dashboard')
      break
    case 'settings':
      router.push('/settings')
      break
    case 'logout':
      await handleLogout()
      break
  }
}

// 退出登录
const handleLogout = async () => {
  try {
    await ElMessageBox.confirm(
      '确定要退出登录吗？',
      '提示',
      {
        confirmButtonText: '确定',
        cancelButtonText: '取消',
        type: 'warning'
      }
    )
    
    await authStore.logout()
    ElMessage.success('已退出登录')
    router.push('/')
  } catch (error) {
    // 用户取消
  }
}

// 头像上传URL和headers
const avatarUploadUrl = computed(() => {
  const baseUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
  return `${baseUrl}/api/v1/auth/avatar`
})

const uploadHeaders = computed(() => {
  const token = authStore.token
  return token ? { 'Authorization': `Bearer ${token}` } : {}
})

// 更新beforeAvatarUpload函数，移除大小限制
const beforeAvatarUpload = (file) => {
  const isImage = file.type.startsWith('image/')
  
  if (!isImage) {
    ElMessage.error('只能上传图片文件！')
    return false
  }
  
  return true
}

// 组件挂载时初始化
onMounted(() => {
  initForm()
})
</script>

<style lang="scss" scoped>
.settings-container {
  min-height: 100vh;
  background-color: #f5f7fa;
}

// 复用Home.vue中的导航样式
.navbar {
  background: white;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  position: sticky;
  top: 0;
  z-index: 1000;
}

.navbar-content {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 64px;
}

.navbar-brand {
  .brand-link {
    display: flex;
    align-items: center;
    text-decoration: none;
    color: #303133;
    font-weight: 600;
    font-size: 18px;
    
    .brand-icon {
      font-size: 24px;
      margin-right: 8px;
    }
    
    .brand-text {
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }
  }
}

.navbar-menu {
  display: flex;
  gap: 32px;
  
  .nav-link {
    text-decoration: none;
    color: #606266;
    font-weight: 500;
    padding: 8px 0;
    position: relative;
    transition: color 0.3s;
    
    &:hover {
      color: #409eff;
    }
    
    &.active {
      color: #409eff;
      
      &::after {
        content: '';
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: #409eff;
        border-radius: 1px;
      }
    }
  }
}

.navbar-actions {
  display: flex;
  align-items: center;
  gap: 12px;
}

.user-dropdown {
  display: flex;
  align-items: center;
  cursor: pointer;
  padding: 8px;
  border-radius: 6px;
  transition: background 0.3s;
  
  &:hover {
    background: #f5f7fa;
  }
  
  .user-avatar {
    margin-right: 8px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  }
  
  .user-name {
    font-weight: 500;
    color: #303133;
  }
}

// 设置内容
.settings-content {
  padding: 40px 0;
}

.settings-header {
  text-align: center;
  margin-bottom: 40px;
}

.settings-title {
  font-size: 36px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 12px;
}

.settings-subtitle {
  font-size: 16px;
  color: #909399;
}

.settings-grid {
  display: grid;
  grid-template-columns: 280px 1fr;
  gap: 30px;
  max-width: 1200px;
  margin: 0 auto;
}

// 侧边栏
.settings-sidebar {
  background: white;
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
  height: fit-content;
}

.sidebar-nav {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.nav-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 16px;
  border: none;
  background: transparent;
  border-radius: 8px;
  cursor: pointer;
  transition: all 0.3s;
  text-align: left;
  
  &:hover {
    background: #f5f7fa;
  }
  
  &.active {
    background: #409eff;
    color: white;
    
    .nav-icon {
      color: white;
    }
  }
}

.nav-icon {
  font-size: 18px;
  color: #909399;
}

.nav-text {
  font-size: 14px;
  font-weight: 500;
}

// 主内容区
.settings-main {
  background: white;
  border-radius: 12px;
  padding: 30px;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.1);
}

.settings-section {
  animation: fadeIn 0.3s ease;
}

@keyframes fadeIn {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.section-header {
  margin-bottom: 30px;
  padding-bottom: 20px;
  border-bottom: 1px solid #e4e7ed;
}

.section-title {
  font-size: 24px;
  font-weight: 600;
  color: #303133;
  margin-bottom: 8px;
}

.section-description {
  font-size: 14px;
  color: #909399;
}

// 个人信息表单
.profile-form {
  .avatar-upload {
    display: flex;
    gap: 30px;
    margin-bottom: 30px;
    padding-bottom: 30px;
    border-bottom: 1px solid #e4e7ed;
  }
  
  .avatar-preview {
    flex-shrink: 0;
  }
  
  .profile-avatar {
    border: 3px solid #e4e7ed;
  }
  
  .avatar-actions {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  
  .upload-hint {
    font-size: 12px;
    color: #909399;
    margin-top: 8px;
  }
}

.profile-form-fields {
  max-width: 600px;
}

.form-hint {
  font-size: 12px;
  color: #909399;
  margin-top: 4px;
}

.readonly-field {
  color: #606266;
  font-size: 14px;
}

// 安全设置
.security-form {
  max-width: 600px;
}

.security-tips {
  margin-top: 40px;
  padding: 20px;
  background: #f5f7fa;
  border-radius: 8px;
  
  .tips-title {
    font-size: 16px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 12px;
  }
  
  .tips-list {
    list-style: none;
    padding: 0;
    margin: 0;
    
    li {
      font-size: 14px;
      color: #606266;
      margin-bottom: 8px;
      padding-left: 20px;
      position: relative;
      
      &::before {
        content: '•';
        position: absolute;
        left: 0;
        color: #409eff;
      }
    }
  }
}

// 账户信息
.account-info {
  .info-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 20px;
    margin-bottom: 40px;
  }
  
  .info-item {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 16px;
    background: #f5f7fa;
    border-radius: 8px;
  }
  
  .info-label {
    font-size: 12px;
    color: #909399;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  
  .info-value {
    font-size: 16px;
    font-weight: 500;
    color: #303133;
  }
}

.account-actions {
  .actions-title {
    font-size: 18px;
    font-weight: 600;
    color: #303133;
    margin-bottom: 16px;
  }
  
  .actions-grid {
    display: flex;
    gap: 16px;
    margin-bottom: 16px;
  }
  
  .actions-warning {
    font-size: 12px;
    color: #f56c6c;
  }
}

// 删除对话框
.delete-dialog-content {
  .delete-confirm {
    margin-top: 20px;
    
    p {
      margin-bottom: 12px;
      color: #606266;
    }
  }
}

// 响应式设计
@media (max-width: 768px) {
  .settings-grid {
    grid-template-columns: 1fr;
  }
  
  .settings-sidebar {
    order: 2;
  }
  
  .settings-main {
    order: 1;
  }
  
  .avatar-upload {
    flex-direction: column;
    align-items: center;
    text-align: center;
  }
  
  .info-grid {
    grid-template-columns: 1fr !important;
  }
  
  .actions-grid {
    flex-direction: column;
  }
  
  .navbar-content {
    flex-direction: column;
    height: auto;
    padding: 16px 0;
  }
  
  .navbar-menu {
    margin: 16px 0;
    gap: 16px;
  }
}
</style>

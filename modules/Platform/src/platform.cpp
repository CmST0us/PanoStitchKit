#include <algorithm>
#include <sstream>

#include "pano/platform/catalog.hpp"
#include "pano/platform/device_services.hpp"
#include "pano/platform/device_session.hpp"

namespace pano {

bool DeviceDescriptor::hasDomain(ResourceDomainID domain) const noexcept {
    return std::find(domains.begin(), domains.end(), domain) != domains.end();
}

std::string DeviceDescriptor::describe() const {
    std::ostringstream out;
    out << name << " [physical=" << physical.value()
        << " backend=" << backend.value();
    if (!driver.empty()) out << " driver=" << driver;
    out << " domains=";
    for (std::size_t index = 0; index < domains.size(); ++index) {
        if (index != 0) out << ',';
        out << domains[index].name();
    }
    out << ']';
    return out.str();
}

Status ProviderRegistry::addErased(ProviderRegistration registration) {
    if (!registration.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "provider 注册缺少 id、能力或实例");
    }
    const bool duplicate = std::any_of(
        registrations_.begin(), registrations_.end(),
        [&registration](const ProviderRegistration& existing) {
            return existing.capability == registration.capability &&
                existing.device == registration.device &&
                existing.id == registration.id;
        });
    if (duplicate) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "同一设备上重复注册了同一个 provider")
            .with("provider", registration.id)
            .with("capability", registration.capability.describe());
    }
    registrations_.push_back(std::move(registration));
    return success();
}

Result<ProviderRegistry> ProviderRegistry::isolate(std::span<const std::string> ids) const {
    ProviderRegistry result=*this;
    std::vector<std::string> visited;
    for (const auto& id:ids) {
        if (std::find(visited.begin(),visited.end(),id)!=visited.end()) continue;
        visited.push_back(id);
        bool found=false;
        for (auto& registration:result.registrations_) if (registration.id==id) {
            found=true;
            if (registration.lifetime!=ProviderLifetime::perSession || !registration.factory)
                return makeError(domain::platform,ErrorCode::unsupported,"Producer requires an independent provider factory").with("provider",id);
            auto fresh=registration.factory();
            if (!fresh || fresh==registration.instance)
                return makeError(domain::platform,ErrorCode::invalidArgument,"Producer factory did not isolate state").with("provider",id);
            registration.instance=std::move(fresh); break;
        }
        if (!found) return makeError(domain::platform,ErrorCode::invalidArgument,"Unknown producer provider").with("provider",id);
    }
    return result;
}

Result<ProviderRegistry> ProviderRegistry::instantiateForSession() const {
    ProviderRegistry session;
    session.registrations_.reserve(registrations_.size());
    for (const ProviderRegistration& registration : registrations_) {
        if (registration.lifetime == ProviderLifetime::shared) {
            session.registrations_.push_back(registration);
            continue;
        }
        ProviderRegistration fresh = registration;
        fresh.instance = registration.factory();
        if (fresh.instance == nullptr) {
            // 工厂第一次（注册时）成功过，这次失败说明它不是可重复调用的。
            // 退化成共享那个样板实例就会把两个会话的状态混在一起，所以这里
            // 让整个会话创建失败。
            return makeError(domain::platform, ErrorCode::internalError,
                             "per-session 工厂第二次调用没造出实例")
                .with("provider", registration.id);
        }
        if (fresh.instance == registration.instance) {
            // 工厂每次返回同一个 shared_ptr——那它根本不是工厂。这种写法
            // 编译得过、跑得过，只有画面会出错，所以必须在这里拦住。
            return makeError(domain::platform, ErrorCode::invalidArgument,
                             "per-session 工厂返回的是同一个实例")
                .with("provider", registration.id);
        }
        session.registrations_.push_back(std::move(fresh));
    }
    return session;
}

Result<ProviderRegistration> ProviderRegistry::find(
    CapabilityID capability, BackendDeviceID device) const {
    for (const ProviderRegistration& registration : registrations_) {
        if (registration.capability == capability &&
            registration.device == device) {
            return registration;
        }
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "该设备上没有注册所需能力")
        .with("capability", capability.describe())
        .with("device", std::to_string(device.value()));
}

Result<ProviderRegistration> ProviderRegistry::findNamed(
    CapabilityID capability, const std::string& id) const {
    for (const ProviderRegistration& registration : registrations_) {
        if (registration.id == id) {
            // 名字对上了但能力对不上，是**另一种错误**：调用方拿错了协议，
            // 不是"没注册"。合并成一个 unsupported 会让诊断说不清是哪种。
            if (registration.capability != capability) {
                return makeError(domain::platform,
                                 ErrorCode::incompatibleSurface,
                                 "该 provider 提供的不是所需能力")
                    .with("provider", id)
                    .with("capability", capability.describe())
                    .with("actual", registration.capability.describe());
            }
            return registration;
        }
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "没有注册这个名字的 provider")
        .with("provider", id)
        .with("capability", capability.describe());
}

std::vector<ProviderRegistration> ProviderRegistry::candidates(
    CapabilityID capability) const {
    std::vector<ProviderRegistration> found;
    for (const ProviderRegistration& registration : registrations_) {
        if (registration.capability == capability) found.push_back(registration);
    }
    return found;
}

Status DeviceCatalog::add(DeviceDescriptor device) {
    if (!device.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "设备描述缺少 physical 或 backend 标识");
    }
    const bool duplicate = std::any_of(
        devices_.begin(), devices_.end(),
        [&device](const DeviceDescriptor& existing) {
            return existing.backend == device.backend;
        });
    if (duplicate) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "重复注册同一个 backend device")
            .with("backend", std::to_string(device.backend.value()));
    }
    devices_.push_back(std::move(device));
    return success();
}

Result<DeviceDescriptor> DeviceCatalog::device(BackendDeviceID backend) const {
    for (const DeviceDescriptor& descriptor : devices_) {
        if (descriptor.backend == backend) return descriptor;
    }
    return makeError(domain::platform, ErrorCode::invalidArgument,
                     "未知的 backend device")
        .with("backend", std::to_string(backend.value()));
}

bool DeviceCatalog::sameHardware(BackendDeviceID a,
                                 BackendDeviceID b) const noexcept {
    const DeviceDescriptor* left = nullptr;
    const DeviceDescriptor* right = nullptr;
    for (const DeviceDescriptor& descriptor : devices_) {
        if (descriptor.backend == a) left = &descriptor;
        if (descriptor.backend == b) right = &descriptor;
    }
    if (left == nullptr || right == nullptr) return false;
    return left->physical == right->physical;
}

std::vector<BackendDeviceID> DeviceCatalog::devicesWithDomain(
    ResourceDomainID domain) const {
    std::vector<BackendDeviceID> found;
    for (const DeviceDescriptor& descriptor : devices_) {
        if (descriptor.hasDomain(domain)) found.push_back(descriptor.backend);
    }
    return found;
}

DeviceSession::DeviceSession(BackendDeviceID device,
                             std::shared_ptr<DeviceResourceServices> services,
                             const ProviderRegistry& registry)
    : device_(device), services_(std::move(services)), registry_(&registry) {}

CapabilityGraph::CapabilityGraph(const DeviceCatalog& catalog,
                                 const ProviderRegistry& registry)
    : catalog_(&catalog), registry_(&registry) {}

std::vector<CapabilityCandidate> CapabilityGraph::candidates(
    CapabilityID capability) const {
    std::vector<CapabilityCandidate> found;
    for (const ProviderRegistration& registration :
         registry_->candidates(capability)) {
        found.push_back(CapabilityCandidate{registration.id,
                                            registration.capability,
                                            registration.device});
    }
    return found;
}

std::vector<CapabilityCandidate> CapabilityGraph::candidates(
    CapabilityID capability, BackendDeviceID device) const {
    std::vector<CapabilityCandidate> found;
    for (CapabilityCandidate& candidate : candidates(capability)) {
        if (candidate.device == device) found.push_back(std::move(candidate));
    }
    return found;
}

bool CapabilityGraph::provides(CapabilityID capability) const {
    return !registry_->candidates(capability).empty();
}

Result<bool> CapabilityGraph::accepts(const CapabilityCandidate& candidate,
                                      const ComputeRequest& request) const {
    auto provider = registry_->acquireNamed<ComputeProviding>(candidate.provider);
    if (!provider) return std::move(provider).error();
    return provider.value()->supports(request);
}

Result<bool> CapabilityGraph::accepts(const CapabilityCandidate& candidate,
                                      const InferenceRequest& request) const {
    auto provider =
        registry_->acquireNamed<InferenceProviding>(candidate.provider);
    if (!provider) return std::move(provider).error();
    return provider.value()->supports(request);
}

Result<bool> CapabilityGraph::accepts(const CapabilityCandidate& candidate,
                                      const ImageOperationRequest& request) const {
    auto provider = registry_->acquireNamed<ImageProcessing>(candidate.provider);
    if (!provider) return std::move(provider).error();
    return provider.value()->supports(request);
}

MissingCapabilityReport CapabilityGraph::check(
    const std::vector<Requirement>& requirements) const {
    MissingCapabilityReport report;
    for (const Requirement& requirement : requirements) {
        const std::vector<CapabilityCandidate> found =
            requirement.device
            ? candidates(requirement.capability, *requirement.device)
            : candidates(requirement.capability);
        if (!found.empty()) continue;

        report.missing.push_back(MissingCapability{
            requirement.stage, requirement.capability,
            requirement.description});

        // 同一能力在别的设备上存在时，把它记成"被设备约束排除"，而不是
        // 让调用方以为这项能力根本不存在。
        if (requirement.device) {
            for (const CapabilityCandidate& elsewhere :
                 candidates(requirement.capability)) {
                std::ostringstream reason;
                reason << "只在 backend device " << elsewhere.device.value()
                       << " 上可用，本次要求绑定到 "
                       << requirement.device->value();
                report.excluded.push_back(
                    ExcludedCandidate{elsewhere.provider, reason.str()});
            }
        }
    }
    return report;
}

}  // namespace pano

namespace pano {

Status DeviceServicesSet::add(BackendDeviceID device,
                              std::shared_ptr<DeviceResourceServices> services,
                              std::shared_ptr<ResourceAccess> access) {
    DeviceServicesEntry entry{device, std::move(services), std::move(access)};
    if (!entry.valid()) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "设备服务登记缺少设备标识或服务");
    }
    const bool duplicate =
        std::any_of(entries_.begin(), entries_.end(),
                    [device](const DeviceServicesEntry& existing) {
                        return existing.device == device;
                    });
    if (duplicate) {
        return makeError(domain::platform, ErrorCode::invalidArgument,
                         "同一台设备登记了两份资源服务")
            .with("device", std::to_string(device.value()));
    }
    entries_.push_back(std::move(entry));
    return success();
}

Result<DeviceResourceServices*> DeviceServicesSet::forDevice(
    BackendDeviceID device) const {
    for (const DeviceServicesEntry& entry : entries_) {
        if (entry.device == device) return entry.services.get();
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这台设备没有登记资源服务，它的输出面无从分配")
        .with("device", std::to_string(device.value()));
}

Result<ResourceAccess*> DeviceServicesSet::accessFor(
    BackendDeviceID device) const {
    for (const DeviceServicesEntry& entry : entries_) {
        if (entry.device != device) continue;
        if (entry.access == nullptr) {
            return makeError(domain::platform, ErrorCode::unsupported,
                             "这台设备登记了服务但没有登记映射口，"
                             "主机字节无从写进它的域")
                .with("device", std::to_string(device.value()));
        }
        return entry.access.get();
    }
    return makeError(domain::platform, ErrorCode::unsupported,
                     "这台设备没有登记资源服务")
        .with("device", std::to_string(device.value()));
}

DeviceResourceServices* DeviceServicesSet::primary() const noexcept {
    return entries_.empty() ? nullptr : entries_.front().services.get();
}

Status DeviceServicesSet::drainAll() {
    // 第一个失败就返回，但**之前的已经排完了**。继续排剩下的会把第一个失败
    // 的原因盖掉，而那是唯一说得出"哪台设备出了问题"的东西。
    for (const DeviceServicesEntry& entry : entries_) {
        if (Status ok = entry.services->executor().drain(); !ok) {
            return std::move(ok).error().with(
                "device", std::to_string(entry.device.value()));
        }
    }
    return success();
}

void DeviceServicesSet::cancelAll() noexcept {
    for (const DeviceServicesEntry& entry : entries_) {
        entry.services->executor().cancel();
    }
}

bool DeviceServicesSet::anyDeviceLost() const noexcept {
    for (const DeviceServicesEntry& entry : entries_) {
        if (entry.services->deviceLost()) return true;
    }
    return false;
}

}  // namespace pano
